from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")  # Headless-safe for WSL; saves crisp PNGs to open in VS Code
import matplotlib.pyplot as plt
import numpy as np

from data_utils import build_flux_plane, load_h5_case, sample_drone_trajectory
from train_pideeponet import CP_AIR, RHO_INF, T_INF, encode_branch, predict_field_si


@jax.jit
def eval_points(params, static, branch_latent, coords_si):
    return jax.vmap(predict_field_si, in_axes=(None, None, None, 0))(
        params, static, branch_latent, coords_si
    )


def evaluate_case(
    params: dict,
    static: dict,
    case: dict,
    out_dir: Path,
    n_flights: int = 20,
    seed: int = 123,
) -> None:
    rng = np.random.default_rng(seed)
    t_rmses, u_rmses, q_preds, q_trues, q_flux_ests = [], [], [], [], []

    iy0 = int(np.argmin(np.abs(case["y"] - 0.0)))
    y0 = float(case["y"][iy0])
    gx, gz = np.meshgrid(case["x"], case["z"], indexing="ij")  # (Nx, Nz)

    for i in range(n_flights):
        flight = sample_drone_trajectory(case, rng, duration=2.5, n_points=64, add_sensor_noise=False)
        branch_latent, q_pred = encode_branch(params, jnp.asarray(flight["branch_input"]))
        q_pred = float(q_pred)

        # Evaluate at the exact end of the flight window (real-time nowcast)
        t_end = flight["t_start"] + flight["duration"]
        it_end = int(np.argmin(np.abs(case["t"] - t_end)))
        tau_end = float(case["t"][it_end] - flight["t_start"])

        # 1. Full y=0 vertical slice prediction
        coords_slice = np.stack([
            gx.ravel(),
            np.full(gx.size, y0, dtype=np.float32),
            gz.ravel(),
            np.full(gx.size, tau_end, dtype=np.float32),
        ], axis=-1)
        preds_slice = np.asarray(eval_points(params, static, branch_latent, jnp.asarray(coords_slice)))
        preds_slice = preds_slice.reshape(len(case["x"]), len(case["z"]), 5)

        mask_slice = case["pde_mask"][it_end, :, iy0, :]  # True outside flame buffer
        T_true = case["T"][it_end, :, iy0, :]
        w_true = case["w"][it_end, :, iy0, :]
        u_true = case["u"][it_end, :, iy0, :]
        v_true = case["v"][it_end, :, iy0, :]

        T_pred = preds_slice[..., 3]
        w_pred = preds_slice[..., 2]
        vel_err_sq = (
            (preds_slice[..., 0] - u_true) ** 2
            + (preds_slice[..., 1] - v_true) ** 2
            + (w_pred - w_true) ** 2
        ) / 3.0

        t_rmses.append(float(np.sqrt(np.mean((T_pred[mask_slice] - T_true[mask_slice]) ** 2))))
        u_rmses.append(float(np.sqrt(np.mean(vel_err_sq[mask_slice]))))
        q_preds.append(q_pred)
        q_trues.append(flight["q_target_kw"])

        # 2. Physics-derived Q from integrated convective enthalpy flux above flame
        flux_coords, flux_da = build_flux_plane(case, tau_eval=tau_end, n_grid=20)
        flux_pred = np.asarray(eval_points(params, static, branch_latent, jnp.asarray(flux_coords)))
        T_fl = np.maximum(flux_pred[:, 3], 220.0)
        rho_fl = RHO_INF * (T_INF / T_fl)
        q_conv = float(np.sum(rho_fl * CP_AIR * (T_fl - T_INF) * flux_pred[:, 2]) * flux_da / 1000.0)
        q_flux_ests.append(q_conv / max(1.0 - case["rad_frac"], 0.1))

        # Save side-by-side diagnostic plot for the first flight of each case
        if i == 0:
            _plot_slice_comparison(
                case, flight, mask_slice, T_true, T_pred, w_true, w_pred,
                q_pred, q_flux_ests[-1], out_dir / f"eval_{case['chid']}.png"
            )

    q_true_mean = float(np.mean(q_trues))
    q_pred_mean = float(np.mean(q_preds))
    q_mae = float(np.mean(np.abs(np.array(q_preds) - np.array(q_trues))))
    q_flux_mae = float(np.mean(np.abs(np.array(q_flux_ests) - np.array(q_trues))))

    print(
        f"{case['chid']:22s} | T_RMSE={np.mean(t_rmses):5.1f} K | U_RMSE={np.mean(u_rmses):4.2f} m/s | "
        f"True Q={q_true_mean:4.1f} kW | Pred Q={q_pred_mean:4.1f} kW (MAE={q_mae:4.1f}) | "
        f"Flux-Q={np.mean(q_flux_ests):4.1f} kW (MAE={q_flux_mae:4.1f})"
    )


def _plot_slice_comparison(
    case, flight, mask_slice, T_true, T_pred, w_true, w_pred, q_pred, q_flux, save_path: Path
) -> None:
    x, z = case["x"], case["z"]
    blocked = ~mask_slice

    cmap_T = plt.get_cmap("inferno").copy()
    cmap_T.set_bad("dimgray")
    cmap_w = plt.get_cmap("viridis").copy()
    cmap_w.set_bad("dimgray")
    cmap_err = plt.get_cmap("magma").copy()
    cmap_err.set_bad("dimgray")

    T_vmax = max(float(np.percentile(T_true[mask_slice], 99.5)), 340.0)
    w_vmax = max(float(np.percentile(w_true[mask_slice], 99.5)), 2.5)
    w_vmin = min(float(np.percentile(w_true[mask_slice], 1.0)), -0.5)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)

    panels = [
        (axes[0, 0], np.ma.masked_where(blocked, T_true), cmap_T, T_INF, T_vmax, "FDS Ground Truth T (K)"),
        (axes[0, 1], np.ma.masked_where(blocked, T_pred), cmap_T, T_INF, T_vmax, "PI-DeepONet Predicted T (K)"),
        (axes[0, 2], np.ma.masked_where(blocked, np.abs(T_pred - T_true)), cmap_err, 0.0, 60.0, "|T_pred - T_true| (K)"),
        (axes[1, 0], np.ma.masked_where(blocked, w_true), cmap_w, w_vmin, w_vmax, "FDS Ground Truth w (m/s)"),
        (axes[1, 1], np.ma.masked_where(blocked, w_pred), cmap_w, w_vmin, w_vmax, "PI-DeepONet Predicted w (m/s)"),
        (axes[1, 2], np.ma.masked_where(blocked, np.abs(w_pred - w_true)), cmap_err, 0.0, 1.5, "|w_pred - w_true| (m/s)"),
    ]

    drone_x = flight["branch_input"][:, 0]
    drone_z = flight["branch_input"][:, 2]

    for ax, field, cmap, vmin, vmax, title in panels:
        im = ax.pcolormesh(x, z, field.T, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
        # Project drone trajectory onto x-z plane for context
        ax.plot(drone_x, drone_z, color="cyan", lw=1.2, alpha=0.8, label="Drone Path (x-z proj)")
        ax.scatter(drone_x[-1], drone_z[-1], color="lime", edgecolors="black", s=35, zorder=5)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")
        fig.colorbar(im, ax=ax, shrink=0.85)

    fig.suptitle(
        f"{case['chid']} | {flight['traj_type'].upper()} @ t={flight['t_start']+flight['duration']:.2f}s | "
        f"True Q={flight['q_target_kw']:.1f} kW | Net Q={q_pred:.1f} kW | Flux-Q={q_flux:.1f} kW (Gray = Blocked Flame)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def main():
    ckpt_path = Path("checkpoints/best_pideeponet.pkl")
    if not ckpt_path.exists():
        ckpt_path = Path("checkpoints/final_pideeponet.pkl")

    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)
    params = jax.device_put(ckpt["params"])
    static = jax.device_put(ckpt["static"])
    print(f"Loaded {ckpt_path} (trained to step {ckpt['step']})")

    out_dir = Path("eval_outputs")
    out_dir.mkdir(exist_ok=True)

    # Evaluate validation + held-out test cases
    eval_tags = ("39_kw", "39kw", "_22", "22_kw", "22kw", "33_kw_wide", "33_kw_wind")
    h5_paths = sorted(
        p for p in Path("h5_dataset").glob("*.h5")
        if not p.name.endswith(".tmp.h5") and any(t in p.stem.lower() for t in eval_tags)
    )

    print("-" * 115)
    for p in h5_paths:
        case = load_h5_case(p)
        evaluate_case(params, static, case, out_dir, n_flights=20)
    print("-" * 115)
    print(f"Saved slice comparison plots to {out_dir}/")


if __name__ == "__main__":
    main()