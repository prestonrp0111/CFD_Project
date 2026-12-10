from pathlib import Path
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_utils import (
    T_INF,
    build_flux_plane,
    load_h5_case,
    sample_multi_drone_flights,
)
from train_pideeponet import (
    CP_AIR,
    RHO_INF,
    encode_branch,
    low_mach_residuals,
    predict_field_si,
)


def mccaffrey_centerline(z: np.ndarray, q_total_kw: float) -> tuple[np.ndarray, np.ndarray]:
    """McCaffrey (1979) experimental centerline correlations (NBSIR 79-1910)."""
    z_star = np.maximum(z, 1e-4) / (q_total_kw ** 0.4)
    w0 = np.empty_like(z_star)
    dT0 = np.empty_like(z_star)
    g, C = 9.81, 0.9

    m_flame = z_star < 0.08
    m_inter = (z_star >= 0.08) & (z_star <= 0.20)
    m_plume = z_star > 0.20

    w0[m_flame] = 6.8 * (q_total_kw ** 0.2) * (z_star[m_flame] ** 0.5)
    dT0[m_flame] = (T_INF / (2.0 * g)) * ((6.8 / C) ** 2)

    w0[m_inter] = 1.9 * (q_total_kw ** 0.2)
    dT0[m_inter] = (T_INF / (2.0 * g)) * ((1.9 / C) ** 2) * (z_star[m_inter] ** -1.0)

    w0[m_plume] = 1.1 * (q_total_kw ** 0.2) * (z_star[m_plume] ** (-1.0 / 3.0))
    dT0[m_plume] = (T_INF / (2.0 * g)) * ((1.1 / C) ** 2) * (z_star[m_plume] ** (-5.0 / 3.0))

    return T_INF + dT0, w0


def plot_xz_slice(
    out_path: Path,
    case_name: str,
    n_drones: int,
    x: np.ndarray,
    z: np.ndarray,
    fds_T: np.ndarray,
    pred_T: np.ndarray,
    fds_w: np.ndarray,
    pred_w: np.ndarray,
    valid_mask_2d: np.ndarray,
    sample_branch: np.ndarray,
    qc_true: float,
    qc_flux_mean: float,
) -> None:
    """2x3 comparison of time-averaged FDS vs PI-DeepONet on the y=0 vertical symmetry plane."""
    err_T = np.where(valid_mask_2d, pred_T - fds_T, np.nan)
    err_w = np.where(valid_mask_2d, pred_w - fds_w, np.nan)
    fds_T_m = np.where(valid_mask_2d, fds_T, np.nan)
    pred_T_m = np.where(valid_mask_2d, pred_T, np.nan)
    fds_w_m = np.where(valid_mask_2d, fds_w, np.nan)
    pred_w_m = np.where(valid_mask_2d, pred_w, np.nan)

    extent = [float(x[0]), float(x[-1]), float(z[0]), float(z[-1])]
    T_vmax = float(np.nanpercentile(fds_T_m, 99.5))
    w_vmax = float(np.nanpercentile(fds_w_m, 99.5))
    err_T_lim = max(25.0, float(np.nanpercentile(np.abs(err_T), 98)))
    err_w_lim = max(0.4, float(np.nanpercentile(np.abs(err_w), 98)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)

    im0 = axes[0, 0].imshow(fds_T_m.T, origin="lower", extent=extent, aspect="auto", cmap="inferno", vmin=T_INF, vmax=T_vmax)
    axes[0, 0].set_title("FDS Time-Mean T (K)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(pred_T_m.T, origin="lower", extent=extent, aspect="auto", cmap="inferno", vmin=T_INF, vmax=T_vmax)
    colors = ["cyan", "lime", "white"]
    drones = sample_branch[None, ...] if sample_branch.ndim == 2 else sample_branch
    for k in range(drones.shape[0]):
        axes[0, 1].plot(drones[k, :, 0], drones[k, :, 2], color=colors[k % len(colors)], lw=1.4, label=f"UAV {k+1} Path")
    axes[0, 1].legend(loc="upper right", fontsize=8)
    axes[0, 1].set_title(f"PI-DeepONet Mean T (K) [{n_drones} UAV]")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    im2 = axes[0, 2].imshow(err_T.T, origin="lower", extent=extent, aspect="auto", cmap="coolwarm", vmin=-err_T_lim, vmax=err_T_lim)
    axes[0, 2].set_title("Temperature Error (Pred - FDS) [K]")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    im3 = axes[1, 0].imshow(fds_w_m.T, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=-0.2, vmax=w_vmax)
    axes[1, 0].set_title("FDS Time-Mean w (m/s)")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    im4 = axes[1, 1].imshow(pred_w_m.T, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=-0.2, vmax=w_vmax)
    axes[1, 1].set_title(f"PI-DeepONet Mean w (m/s) [{n_drones} UAV]")
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    im5 = axes[1, 2].imshow(err_w.T, origin="lower", extent=extent, aspect="auto", cmap="coolwarm", vmin=-err_w_lim, vmax=err_w_lim)
    axes[1, 2].set_title("Velocity Error (Pred - FDS) [m/s]")
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    for ax in axes.ravel():
        ax.set_xlabel("x (m)")
        ax.set_ylabel("z (m)")

    fig.suptitle(
        f"Held-Out Test: {case_name} ({n_drones} UAV, y=0 slice) | "
        f"True Qc={qc_true:.1f} kW vs CFD Flux Qc={qc_flux_mean:.1f} kW",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_mccaffrey_centerline(
    out_path: Path,
    case_name: str,
    n_drones: int,
    z: np.ndarray,
    fds_T_cl: np.ndarray,
    pred_T_cl_all: np.ndarray,
    fds_w_cl: np.ndarray,
    pred_w_cl_all: np.ndarray,
    q_total_kw: float,
    max_flame_z: float,
) -> None:
    """Compare McCaffrey (1979) experimental scaling vs FDS vs PI-DeepONet along x=0, y=0."""
    mc_T, mc_w = mccaffrey_centerline(z, q_total_kw)
    pred_T_mean, pred_T_std = pred_T_cl_all.mean(axis=0), pred_T_cl_all.std(axis=0)
    pred_w_mean, pred_w_std = pred_w_cl_all.mean(axis=0), pred_w_cl_all.std(axis=0)

    above = z >= max_flame_z
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)

    ax1.axhspan(0.0, max_flame_z, color="orange", alpha=0.14, label="Masked Combustion Zone")
    ax1.plot(mc_T[above], z[above], "k--", lw=2.0, label="McCaffrey (1979) Exp.")
    ax1.plot(fds_T_cl[above], z[above], "b-", lw=2.2, label="FDS Time-Mean")
    ax1.plot(pred_T_mean[above], z[above], "r-", lw=2.2, label=f"PI-DeepONet ({n_drones} UAV)")
    ax1.fill_betweenx(
        z[above],
        pred_T_mean[above] - pred_T_std[above],
        pred_T_mean[above] + pred_T_std[above],
        color="red",
        alpha=0.20,
        label="±1σ across flights",
    )
    ax1.set_xlabel("Centerline Temperature T (K)")
    ax1.set_ylabel("Height z (m)")
    ax1.set_title("Centerline Temperature Profile")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.axhspan(0.0, max_flame_z, color="orange", alpha=0.14, label="Masked Combustion Zone")
    ax2.plot(mc_w[above], z[above], "k--", lw=2.0, label="McCaffrey (1979) Exp.")
    ax2.plot(fds_w_cl[above], z[above], "b-", lw=2.2, label="FDS Time-Mean")
    ax2.plot(pred_w_mean[above], z[above], "r-", lw=2.2, label=f"PI-DeepONet ({n_drones} UAV)")
    ax2.fill_betweenx(
        z[above],
        pred_w_mean[above] - pred_w_std[above],
        pred_w_mean[above] + pred_w_std[above],
        color="red",
        alpha=0.20,
        label="±1σ across flights",
    )
    ax2.set_xlabel("Centerline Vertical Velocity w (m/s)")
    ax2.set_ylabel("Height z (m)")
    ax2.set_title("Centerline Updraft Velocity Profile")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.suptitle(
        f"Unseen Benchmark: {case_name} ({n_drones} UAV, Q_total = {q_total_kw:.1f} kW)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_qc_bar_comparison(out_path: Path, results: list[dict], n_drones: int) -> None:
    """Bar chart comparing True Qc vs Direct ML Head vs CFD Control-Volume Flux across test cases."""
    names = [r["name"].replace("McCaffrey_", "") for r in results]
    qc_true = [r["qc_true"] for r in results]
    qc_head = [r["qc_head_mean"] for r in results]
    qc_flux = [r["qc_flux_mean"] for r in results]
    qc_flux_std = [r["qc_flux_std"] for r in results]

    idx = np.arange(len(names))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.bar(idx - w, qc_true, width=w, label="FDS Ground Truth Qc", color="#2c3e50")
    ax.bar(idx, qc_head, width=w, label="Direct ML Head Qc", color="#e67e22")
    ax.bar(idx + w, qc_flux, width=w, yerr=qc_flux_std, capsize=4, label="CFD Flux Integral Qc (±1σ)", color="#27ae60")

    ax.set_xticks(idx)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Convective Heat Release Rate Qc (kW)")
    ax.set_title(f"Held-Out Qc Recovery ({n_drones} UAV): Direct ML vs CFD Control-Volume Flux")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_1_vs_2_uav_summary(out_path: Path, res_1: list[dict], res_2: list[dict]) -> None:
    """Side-by-side comparison of 1-UAV vs 2-UAV errors across all held-out test cases."""
    by_name_1 = {r["name"]: r for r in res_1}
    by_name_2 = {r["name"]: r for r in res_2}
    common = [r["name"] for r in res_1 if r["name"] in by_name_2]
    if not common:
        return

    labels = [n.replace("McCaffrey_", "") for n in common]
    flux_err_1 = [by_name_1[n]["flux_rel_err"] for n in common]
    flux_err_2 = [by_name_2[n]["flux_rel_err"] for n in common]
    core_t_1 = [by_name_1[n]["core_T_rmse"] for n in common]
    core_t_2 = [by_name_2[n]["core_T_rmse"] for n in common]
    mean_w_1 = [by_name_1[n]["mean_w_rmse"] for n in common]
    mean_w_2 = [by_name_2[n]["mean_w_rmse"] for n in common]

    x = np.arange(len(labels))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), constrained_layout=True)

    axes[0].bar(x - w / 2, flux_err_1, width=w, label="1 UAV", color="#5dADE2")
    axes[0].bar(x + w / 2, flux_err_2, width=w, label="2 UAV", color="#1f618d")
    axes[0].set_title("CFD Flux Qc Error (%)")
    axes[0].set_ylabel("Relative Error (%)")

    axes[1].bar(x - w / 2, core_t_1, width=w, label="1 UAV", color="#f5b041")
    axes[1].bar(x + w / 2, core_t_2, width=w, label="2 UAV", color="#b9770e")
    axes[1].set_title("Plume-Core Time-Mean T RMSE (K)")
    axes[1].set_ylabel("RMSE (K)")

    axes[2].bar(x - w / 2, mean_w_1, width=w, label="1 UAV", color="#58d68d")
    axes[2].bar(x + w / 2, mean_w_2, width=w, label="2 UAV", color="#1e8449")
    axes[2].set_title("Time-Mean Updraft w RMSE (m/s)")
    axes[2].set_ylabel("RMSE (m/s)")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

    fig.suptitle("Cooperative Sensing Ablation: 1 UAV vs. 2 UAV (Held-Out Test Set)", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def sample_valid_colloc_fast(case: dict, rng: np.random.Generator, duration: float, n: int = 256) -> np.ndarray:
    """Fast O(n) rejection sampler for valid PDE collocation points."""
    t, x, y, z = case["t"], case["x"], case["y"], case["z"]
    chunks = []
    while sum(len(c) for c in chunks) < n:
        it_c = rng.integers(0, len(t), size=512)
        ix_c = rng.integers(1, len(x) - 1, size=512)
        iy_c = rng.integers(1, len(y) - 1, size=512)
        iz_c = rng.integers(1, len(z) - 1, size=512)
        ok = case["pde_mask"][it_c, ix_c, iy_c, iz_c]
        if np.any(ok):
            chunks.append(np.column_stack([
                x[ix_c[ok]], y[iy_c[ok]], z[iz_c[ok]], rng.uniform(0.0, duration, size=int(ok.sum()))
            ]).astype(np.float32))
    return np.concatenate(chunks, axis=0)[:n]


def evaluate_for_uav_count(
    n_drones: int,
    h5_paths: list[Path],
    eval_flight_fields,
    duration: float = 2.5,
    n_flights: int = 16,
    seed: int = 2026,
) -> list[dict]:
    """Run full test-suite evaluation for a given number of cooperative UAVs."""
    out_dir = Path(f"eval_outputs_{n_drones}uav")
    out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed + n_drones * 100)
    results = []

    print(f"\n================ EVALUATION: {n_drones} UAV ================")
    print(
        f"{'Held-Out Case':22s} | {'Qc True':>7s} | {'Qc Head':>7s} | {'Qc Flux':>7s} | "
        f"{'Flux Err':>8s} | {'Slice T':>8s} | {'Core T':>8s} | {'Mean w':>8s} | {'PDE RMS':>7s} | {'ms':>5s}"
    )
    print("-" * 116)

    for p in h5_paths:
        case = load_h5_case(p, time_stride=2)
        x, y, z = case["x"], case["y"], case["z"]
        iy0 = int(np.argmin(np.abs(y - 0.0)))
        ix0 = int(np.argmin(np.abs(x - 0.0)))

        fds_T_mean = np.mean(case["T"][:, :, iy0, :], axis=0)
        fds_w_mean = np.mean(case["w"][:, :, iy0, :], axis=0)
        valid_2d = np.mean(case["pde_mask"][:, :, iy0, :], axis=0) > 0.95
        core_2d = valid_2d & (fds_T_mean > (T_INF + 10.0))

        gx, gz = np.meshgrid(x, z, indexing="ij")
        slice_coords_j = jnp.asarray(np.stack([
            gx.ravel(),
            np.full(gx.size, float(y[iy0]), dtype=np.float32),
            gz.ravel(),
            np.full(gx.size, duration, dtype=np.float32),
        ], axis=-1))

        flux_coords_np, flux_dA = build_flux_plane(case, tau_eval=duration, n_grid=20, rng=None)
        flux_coords_j = jnp.asarray(flux_coords_np)
        colloc_j = jnp.asarray(sample_valid_colloc_fast(case, rng, duration, n=256))

        qc_head_preds, qc_flux_preds, pde_rms_list = [], [], []
        pred_T_slices, pred_w_slices = [], []
        sample_branch = None
        inf_times_ms = []

        for _ in range(n_flights):
            try:
                flight = sample_multi_drone_flights(
                    case, rng, n_drones=n_drones, duration=duration, n_points=64, add_sensor_noise=False
                )
            except RuntimeError:
                continue

            if sample_branch is None:
                sample_branch = flight["branch_input"]

            b_in = jnp.asarray(flight["branch_input"])
            t_s = time.perf_counter()
            qc_head, pred_slice, pred_flux, res = eval_flight_fields(b_in, slice_coords_j, flux_coords_j, colloc_j)
            pred_slice.block_until_ready()
            inf_times_ms.append((time.perf_counter() - t_s) * 1000.0)

            pred_slice_np = np.asarray(pred_slice).reshape(len(x), len(z), 5)
            pred_T_slices.append(pred_slice_np[..., 3])
            pred_w_slices.append(pred_slice_np[..., 2])

            pf = np.asarray(pred_flux)
            w_p = pf[:, 2]
            T_p = np.maximum(pf[:, 3], 220.0)
            rho_p = RHO_INF * (T_INF / T_p)
            qc_flux = float(np.sum(rho_p * CP_AIR * (T_p - T_INF) * w_p) * flux_dA / 1000.0)

            qc_head_preds.append(float(qc_head))
            qc_flux_preds.append(qc_flux)
            pde_rms_list.append(float(np.sqrt(np.mean(np.asarray(res) ** 2))))

        if not pred_T_slices:
            print(f"{p.stem:22s} | FAILED to sample valid flame-free drone flights.")
            del case
            continue

        pred_T_slices = np.stack(pred_T_slices, axis=0)
        pred_w_slices = np.stack(pred_w_slices, axis=0)
        pred_T_mean = np.mean(pred_T_slices, axis=0)
        pred_w_mean = np.mean(pred_w_slices, axis=0)

        q_total_true = float(np.mean(case["hrr_kw"]))
        qc_true = (1.0 - case["rad_frac"]) * q_total_true
        qc_head_mean = float(np.mean(qc_head_preds))
        qc_flux_mean = float(np.mean(qc_flux_preds))
        qc_flux_std = float(np.std(qc_flux_preds))
        flux_rel_err = 100.0 * abs(qc_flux_mean - qc_true) / max(qc_true, 1e-3)

        mean_T_rmse = float(np.sqrt(np.mean((pred_T_mean[valid_2d] - fds_T_mean[valid_2d]) ** 2)))
        core_T_rmse = (
            float(np.sqrt(np.mean((pred_T_mean[core_2d] - fds_T_mean[core_2d]) ** 2)))
            if np.any(core_2d)
            else float("nan")
        )
        mean_w_rmse = float(np.sqrt(np.mean((pred_w_mean[valid_2d] - fds_w_mean[valid_2d]) ** 2)))
        pde_rms = float(np.mean(pde_rms_list))
        inf_ms = float(np.mean(inf_times_ms[1:])) if len(inf_times_ms) > 1 else inf_times_ms[0]

        print(
            f"{p.stem:22s} | {qc_true:5.1f}kW | {qc_head_mean:5.1f}kW | {qc_flux_mean:5.1f}kW | "
            f"{flux_rel_err:6.1f}%  | {mean_T_rmse:6.2f} K | {core_T_rmse:6.2f} K | "
            f"{mean_w_rmse:6.3f}m/s | {pde_rms:7.4f} | {inf_ms:5.1f}"
        )

        results.append({
            "name": p.stem,
            "qc_true": qc_true,
            "qc_head_mean": qc_head_mean,
            "qc_flux_mean": qc_flux_mean,
            "qc_flux_std": qc_flux_std,
            "flux_rel_err": flux_rel_err,
            "mean_T_rmse": mean_T_rmse,
            "core_T_rmse": core_T_rmse,
            "mean_w_rmse": mean_w_rmse,
            "pde_rms": pde_rms,
        })

        plot_xz_slice(
            out_dir / f"{p.stem}_xz_slice.png",
            p.stem, n_drones, x, z, fds_T_mean, pred_T_mean, fds_w_mean, pred_w_mean,
            valid_2d, sample_branch, qc_true, qc_flux_mean,
        )

        if "wind" not in p.stem.lower():
            plot_mccaffrey_centerline(
                out_dir / f"{p.stem}_centerline.png",
                p.stem, n_drones, z, fds_T_mean[ix0, :], pred_T_slices[:, ix0, :],
                fds_w_mean[ix0, :], pred_w_slices[:, ix0, :],
                q_total_true, case["max_flame_z"],
            )

        del case

    if results:
        plot_qc_bar_comparison(out_dir / "qc_comparison.png", results, n_drones)

    return results


def main():
    ckpt_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("checkpoints/best_pideeponet.pkl")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)

    params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
    static = jax.tree_util.tree_map(jnp.asarray, ckpt["static"])
    print(f"Loaded {ckpt_path} (step {ckpt['step']})")
    print(f"Validation snapshot metrics: {ckpt['val_metrics']}")

    @jax.jit
    def eval_flight_fields(branch_input, slice_coords, flux_coords, colloc_coords):
        latent, qc_head = encode_branch(params, branch_input)
        pred_slice = jax.vmap(predict_field_si, in_axes=(None, None, None, 0))(params, static, latent, slice_coords)
        pred_flux = jax.vmap(predict_field_si, in_axes=(None, None, None, 0))(params, static, latent, flux_coords)
        res = jax.vmap(low_mach_residuals, in_axes=(None, None, None, 0))(params, static, latent, colloc_coords)
        return qc_head, pred_slice, pred_flux, res

    test_tags = ("_22", "22_kw", "22kw", "_90_kw", "_90kw", "33_kw_wide", "33_kw_wind")
    h5_paths = [
        p for p in sorted(Path("h5_dataset").glob("*.h5"))
        if not p.name.endswith(".tmp.h5") and any(tag in p.stem.lower() for tag in test_tags)
    ]

    res_1 = evaluate_for_uav_count(1, h5_paths, eval_flight_fields)
    res_2 = evaluate_for_uav_count(2, h5_paths, eval_flight_fields)

    if res_1 and res_2:
        by_name_1 = {r["name"]: r for r in res_1}
        by_name_2 = {r["name"]: r for r in res_2}
        common = [r["name"] for r in res_1 if r["name"] in by_name_2]

        print("\n================ SIDE-BY-SIDE: 1 UAV vs. 2 UAV ================")
        print(
            f"{'Case':22s} | {'FluxErr 1->2':>15s} | {'CoreT 1->2 (K)':>16s} | {'MeanW 1->2 (m/s)':>17s}"
        )
        print("-" * 78)
        for n in common:
            r1, r2 = by_name_1[n], by_name_2[n]
            print(
                f"{n:22s} | {r1['flux_rel_err']:5.1f}% -> {r2['flux_rel_err']:5.1f}% | "
                f"{r1['core_T_rmse']:6.2f} -> {r2['core_T_rmse']:6.2f} | "
                f"{r1['mean_w_rmse']:6.3f} -> {r2['mean_w_rmse']:6.3f}"
            )

        summary_path = Path("eval_outputs_2uav/uav_comparison_1_vs_2.png")
        plot_1_vs_2_uav_summary(summary_path, res_1, res_2)
        print(f"\nSaved 1-vs-2 UAV summary chart to {summary_path.resolve()}")


if __name__ == "__main__":
    main()