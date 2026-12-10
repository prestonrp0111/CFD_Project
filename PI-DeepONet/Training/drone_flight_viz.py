from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np


def _ensure_project_on_path() -> Path:
    """Ensure the CFD_Project root (and Training dir) are importable regardless of cwd."""
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent if script_dir.name == "Training" else script_dir
    for candidate in (project_root, script_dir):
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    return project_root


PROJECT_ROOT = _ensure_project_on_path()

from sample_drone_trajectory import load_h5_case, sample_drone_trajectory  # noqa: E402
from train_pideeponet import T_INF, encode_branch, predict_field_si  # noqa: E402


def _resolve_path(path: Path, default_rel: str) -> Path:
    """Resolve CLI paths relative to CWD first, falling back to PROJECT_ROOT."""
    if path.is_absolute():
        return path
    if path.exists() or path.parent.exists():
        return path
    root_candidate = PROJECT_ROOT / path
    if root_candidate.exists() or root_candidate.parent.exists():
        return root_candidate
    return PROJECT_ROOT / default_rel


def _find_default_h5() -> Path:
    for search_dir in (Path("h5_dataset"), PROJECT_ROOT / "h5_dataset"):
        if search_dir.exists():
            h5_files = [p for p in sorted(search_dir.glob("*.h5")) if not p.name.endswith(".tmp.h5")]
            if h5_files:
                return h5_files[0]
    raise FileNotFoundError(
        f"No .h5 files found in h5_dataset/ (checked CWD and {PROJECT_ROOT / 'h5_dataset'}). Pass --h5 explicitly."
    )


def _is_valid_time_avg_cache(cache_data: object) -> bool:
    if not isinstance(cache_data, dict):
        return False
    sl = cache_data.get("slice")
    if not isinstance(sl, dict):
        return False
    required_slice_keys = {
        "plane",
        "pos",
        "axis1_name",
        "axis2_name",
        "c1",
        "c2",
        "n_time_avg",
        "coords_all_t",
        "gt_u_mean",
        "gt_v_mean",
        "gt_w_mean",
        "gt_T_mean",
    }
    return required_slice_keys.issubset(sl.keys()) and int(sl["n_time_avg"]) >= 1


def build_cache(
    h5_path: Path,
    cache_path: Path,
    duration: float = 2.5,
    n_points: int = 64,
    n_time_avg: int = 9,
    seed: int = 42,
    slice_plane: str = "y",
    slice_pos: float = 0.0,
) -> tuple[dict, dict]:
    if n_time_avg < 1:
        raise ValueError(f"n_time_avg must be >= 1, got {n_time_avg}")

    t_all = time.perf_counter()

    t0 = time.perf_counter()
    h5_data = load_h5_case(h5_path)
    load_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    rng = np.random.default_rng(seed)
    flight = sample_drone_trajectory(
        h5_data,
        rng=rng,
        duration=duration,
        n_points=n_points,
        add_sensor_noise=False,
    )
    sample_sec = time.perf_counter() - t1

    t_grid = h5_data["t"]
    x_grid = h5_data["x"]
    y_grid = h5_data["y"]
    z_grid = h5_data["z"]

    taus = np.linspace(0.0, float(duration), n_time_avg, dtype=np.float32)
    t_abs_list = flight["t_start"] + taus
    t_indices = [int(np.argmin(np.abs(t_grid - ta))) for ta in t_abs_list]
    it_mid = t_indices[len(t_indices) // 2]

    if slice_plane == "y":
        idx_slice = int(np.argmin(np.abs(y_grid - slice_pos)))
        axis1_name, axis2_name = "x", "z"
        c1, c2 = x_grid, z_grid
        g1, g2 = np.meshgrid(c1, c2, indexing="ij")
        fixed_c = np.full(g1.size, float(y_grid[idx_slice]), dtype=np.float32)

        coords_per_t = [
            np.stack(
                [g1.ravel(), fixed_c, g2.ravel(), np.full(g1.size, float(tau_val), dtype=np.float32)],
                axis=-1,
            ).astype(np.float32)
            for tau_val in taus
        ]
        gt_u_mean = np.mean([h5_data["u"][it, :, idx_slice, :] for it in t_indices], axis=0)
        gt_v_mean = np.mean([h5_data["v"][it, :, idx_slice, :] for it in t_indices], axis=0)
        gt_w_mean = np.mean([h5_data["w"][it, :, idx_slice, :] for it in t_indices], axis=0)
        gt_T_mean = np.mean([h5_data["T"][it, :, idx_slice, :] for it in t_indices], axis=0)
        slice_actual_pos = float(y_grid[idx_slice])

    elif slice_plane == "x":
        idx_slice = int(np.argmin(np.abs(x_grid - slice_pos)))
        axis1_name, axis2_name = "y", "z"
        c1, c2 = y_grid, z_grid
        g1, g2 = np.meshgrid(c1, c2, indexing="ij")
        fixed_c = np.full(g1.size, float(x_grid[idx_slice]), dtype=np.float32)

        coords_per_t = [
            np.stack(
                [fixed_c, g1.ravel(), g2.ravel(), np.full(g1.size, float(tau_val), dtype=np.float32)],
                axis=-1,
            ).astype(np.float32)
            for tau_val in taus
        ]
        gt_u_mean = np.mean([h5_data["u"][it, idx_slice, :, :] for it in t_indices], axis=0)
        gt_v_mean = np.mean([h5_data["v"][it, idx_slice, :, :] for it in t_indices], axis=0)
        gt_w_mean = np.mean([h5_data["w"][it, idx_slice, :, :] for it in t_indices], axis=0)
        gt_T_mean = np.mean([h5_data["T"][it, idx_slice, :, :] for it in t_indices], axis=0)
        slice_actual_pos = float(x_grid[idx_slice])

    else:
        raise ValueError("slice_plane must be 'x' or 'y'")

    slice_coords_all_t = np.concatenate(coords_per_t, axis=0).astype(np.float32)

    blocked = h5_data["pde_mask"][it_mid] < 0.5
    ix, iy, iz = np.where(blocked)
    zf = z_grid[iz]
    above_floor = zf > 0.0
    flame_xyz = np.column_stack([x_grid[ix[above_floor]], y_grid[iy[above_floor]], zf[above_floor]]).astype(np.float32)
    if len(flame_xyz) > 4000:
        pick = np.random.default_rng(seed).choice(len(flame_xyz), size=4000, replace=False)
        flame_xyz = flame_xyz[pick]

    payload = {
        "chid": h5_data["chid"],
        "source_h5": str(h5_path),
        "flight": flight,
        "taus": taus,
        "t_window": (float(t_grid[t_indices[0]]), float(t_grid[t_indices[-1]])),
        "bounds": {
            "x": (float(x_grid[0]), float(x_grid[-1])),
            "y": (float(y_grid[0]), float(y_grid[-1])),
            "z": (0.0, float(z_grid[-1])),
        },
        "flame_xyz": flame_xyz,
        "slice": {
            "plane": slice_plane,
            "pos": slice_actual_pos,
            "axis1_name": axis1_name,
            "axis2_name": axis2_name,
            "c1": c1.astype(np.float32),
            "c2": c2.astype(np.float32),
            "n_time_avg": int(n_time_avg),
            "coords_all_t": slice_coords_all_t,
            "gt_u_mean": gt_u_mean.astype(np.float32),
            "gt_v_mean": gt_v_mean.astype(np.float32),
            "gt_w_mean": gt_w_mean.astype(np.float32),
            "gt_T_mean": gt_T_mean.astype(np.float32),
        },
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    timings = {
        "load_h5_sec": load_sec,
        "sample_flight_sec": sample_sec,
        "precompute_total_sec": time.perf_counter() - t_all,
    }
    return payload, timings


def load_model_checkpoint(ckpt_path: Path) -> tuple[dict, dict, int]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)
    params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
    static = jax.tree_util.tree_map(jnp.asarray, ckpt["static"])
    step = int(ckpt.get("step", -1))
    return params, static, step


def _extract_inplane_flow(
    plane: str,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    if plane == "y":
        c1_vel, c2_vel = u, w
        label_1, label_2 = "u (m/s)", "w (m/s)"
    else:
        c1_vel, c2_vel = v, w
        label_1, label_2 = "v (m/s)", "w (m/s)"
    speed_2d = np.hypot(c1_vel, c2_vel)
    return speed_2d, c1_vel, c2_vel, label_1, label_2


def plot_flight_flow_and_temp(
    cache_data: dict,
    pred_mean_field: np.ndarray,
    qc_pred_kw: float,
    save_path: Path | None = None,
    show: bool = True,
) -> plt.Figure:
    flight = cache_data["flight"]
    branch = flight["branch_input"]  # (N, 8): [x, y, z, tau, u, v, w, T]
    x, y, z, _, _, _, _, T_d = branch.T

    sl = cache_data["slice"]
    n1, n2 = len(sl["c1"]), len(sl["c2"])
    grid_pred_mean = pred_mean_field.reshape(n1, n2, 5)

    pred_speed, pred_v1, pred_v2, label_1, label_2 = _extract_inplane_flow(
        sl["plane"],
        grid_pred_mean[..., 0],
        grid_pred_mean[..., 1],
        grid_pred_mean[..., 2],
    )
    pred_T_mean = grid_pred_mean[..., 3]

    fds_speed, fds_v1, fds_v2, _, _ = _extract_inplane_flow(
        sl["plane"],
        sl["gt_u_mean"],
        sl["gt_v_mean"],
        sl["gt_w_mean"],
    )
    fds_T_mean = sl["gt_T_mean"]
    err_T_mean = pred_T_mean - fds_T_mean

    speed_vmax = max(
        float(np.percentile(fds_speed, 99)),
        float(np.percentile(pred_speed, 99)),
        0.5,
    )
    t_vmin = float(T_INF)
    t_vmax = max(
        float(np.percentile(fds_T_mean, 99.5)),
        float(np.percentile(pred_T_mean, 99.5)),
        float(T_INF) + 10.0,
    )
    err_T_lim = max(15.0, float(np.percentile(np.abs(err_T_mean), 98)))

    c1_2d, c2_2d = np.meshgrid(sl["c1"], sl["c2"], indexing="ij")
    extent = [float(sl["c1"][0]), float(sl["c1"][-1]), float(sl["c2"][0]), float(sl["c2"][-1])]
    d_c1 = x if sl["axis1_name"] == "x" else y
    d_c2 = z
    step1 = max(1, n1 // 20)
    step2 = max(1, n2 // 20)
    t0_w, t1_w = cache_data["t_window"]

    fig = plt.figure(figsize=(18.5, 10.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.15, 1.15])

    # ==================== LEFT (ROWS 0–1, COL 0): 3D DRONE TRAJECTORY ====================
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")

    flame_xyz = cache_data["flame_xyz"]
    if len(flame_xyz) > 0:
        ax3d.scatter(
            flame_xyz[:, 0],
            flame_xyz[:, 1],
            flame_xyz[:, 2],
            color="orangered",
            alpha=0.12,
            s=9,
            depthshade=False,
            label="Blocked Flame Buffer",
        )

    pts = np.column_stack([x, y, z]).reshape(-1, 1, 3)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    T_seg = 0.5 * (T_d[:-1] + T_d[1:])
    norm_t = plt.Normalize(vmin=float(T_INF), vmax=max(float(T_d.max()), float(T_INF) + 15.0))

    lc = Line3DCollection(segs, cmap="inferno", norm=norm_t, linewidths=3.0)
    lc.set_array(T_seg)
    ax3d.add_collection3d(lc)

    ax3d.scatter(x, y, z, c=T_d, cmap="inferno", norm=norm_t, s=16, alpha=0.85)
    ax3d.scatter(x[0], y[0], z[0], color="limegreen", edgecolors="black", s=65, zorder=10, label="Start (τ=0)")
    ax3d.scatter(
        x[-1], y[-1], z[-1], color="cyan", edgecolors="black", marker="^", s=75, zorder=10,
        label=f"End (τ={flight['duration']:.1f}s)"
    )

    c1_lo, c1_hi = float(sl["c1"][0]), float(sl["c1"][-1])
    z_lo, z_hi = cache_data["bounds"]["z"]
    if sl["plane"] == "y":
        px, pz = np.meshgrid([c1_lo, c1_hi], [z_lo, z_hi])
        py = np.full_like(px, sl["pos"])
        ax3d.plot_surface(px, py, pz, alpha=0.10, color="deepskyblue")
    else:
        py, pz = np.meshgrid([c1_lo, c1_hi], [z_lo, z_hi])
        px = np.full_like(py, sl["pos"])
        ax3d.plot_surface(px, py, pz, alpha=0.10, color="deepskyblue")

    cbar3d = fig.colorbar(lc, ax=ax3d, shrink=0.68, pad=0.08)
    cbar3d.set_label("Drone T (K)")

    ax3d.set_xlim(*cache_data["bounds"]["x"])
    ax3d.set_ylim(*cache_data["bounds"]["y"])
    ax3d.set_zlim(*cache_data["bounds"]["z"])
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title(
        f"3D Drone Flight ({flight['traj_type']})\nPred Qc={qc_pred_kw:.1f} kW (True {flight['q_target_kw']:.1f} kW)"
    )
    ax3d.legend(loc="upper left", fontsize=8)

    # ==================== TOP ROW (ROW 0, COLS 1–2): TIME-AVERAGED 2D FLOW ====================
    ax_flow_fds = fig.add_subplot(gs[0, 1])
    im_ff = ax_flow_fds.imshow(
        fds_speed.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=speed_vmax,
    )
    cbar_ff = fig.colorbar(im_ff, ax=ax_flow_fds, fraction=0.046, pad=0.04)
    cbar_ff.set_label(f"Time-Mean Speed |({label_1}, {label_2})| (m/s)")
    ax_flow_fds.quiver(
        c1_2d[::step1, ::step2],
        c2_2d[::step1, ::step2],
        fds_v1[::step1, ::step2],
        fds_v2[::step1, ::step2],
        color="black",
        alpha=0.75,
        scale_units="xy",
    )
    ax_flow_fds.plot(d_c1, d_c2, color="lime", lw=1.6, ls="--", label="Drone Path (proj.)")
    ax_flow_fds.legend(loc="upper right", fontsize=8)
    ax_flow_fds.set_xlabel(f"{sl['axis1_name']} (m)")
    ax_flow_fds.set_ylabel(f"{sl['axis2_name']} (m)")
    ax_flow_fds.set_title(f"FDS Time-Avg Flow ({sl['plane']}={sl['pos']:.2f}m, t={t0_w:.2f}–{t1_w:.2f}s)")

    ax_flow_nn = fig.add_subplot(gs[0, 2], sharex=ax_flow_fds, sharey=ax_flow_fds)
    im_fn = ax_flow_nn.imshow(
        pred_speed.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=speed_vmax,
    )
    cbar_fn = fig.colorbar(im_fn, ax=ax_flow_nn, fraction=0.046, pad=0.04)
    cbar_fn.set_label(f"Time-Mean Speed |({label_1}, {label_2})| (m/s)")
    ax_flow_nn.quiver(
        c1_2d[::step1, ::step2],
        c2_2d[::step1, ::step2],
        pred_v1[::step1, ::step2],
        pred_v2[::step1, ::step2],
        color="black",
        alpha=0.75,
        scale_units="xy",
    )
    ax_flow_nn.plot(d_c1, d_c2, color="lime", lw=1.6, ls="--", label="Drone Path (proj.)")
    ax_flow_nn.legend(loc="upper right", fontsize=8)
    ax_flow_nn.set_xlabel(f"{sl['axis1_name']} (m)")
    ax_flow_nn.set_ylabel(f"{sl['axis2_name']} (m)")
    ax_flow_nn.set_title(f"Raw NN Time-Avg Flow ({sl['plane']}={sl['pos']:.2f}m, τ=0–{flight['duration']:.2f}s)")

    # ==================== BOTTOM ROW (ROW 1, COLS 1–2): FDS T, RAW NN T, AND DIFFERENCE ====================
    sub_gs = gs[1, 1:].subgridspec(1, 3)

    ax_t_fds = fig.add_subplot(sub_gs[0, 0], sharex=ax_flow_fds, sharey=ax_flow_fds)
    im_tf = ax_t_fds.imshow(
        fds_T_mean.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="inferno",
        vmin=t_vmin,
        vmax=t_vmax,
    )
    cbar_tf = fig.colorbar(im_tf, ax=ax_t_fds, fraction=0.046, pad=0.04)
    cbar_tf.set_label("T (K)")
    ax_t_fds.set_xlabel(f"{sl['axis1_name']} (m)")
    ax_t_fds.set_ylabel(f"{sl['axis2_name']} (m)")
    ax_t_fds.set_title("FDS Time-Avg T")

    ax_t_nn = fig.add_subplot(sub_gs[0, 1], sharex=ax_flow_fds, sharey=ax_flow_fds)
    im_tn = ax_t_nn.imshow(
        pred_T_mean.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="inferno",
        vmin=t_vmin,
        vmax=t_vmax,
    )
    cbar_tn = fig.colorbar(im_tn, ax=ax_t_nn, fraction=0.046, pad=0.04)
    cbar_tn.set_label("T (K)")
    ax_t_nn.set_xlabel(f"{sl['axis1_name']} (m)")
    ax_t_nn.set_ylabel(f"{sl['axis2_name']} (m)")
    ax_t_nn.set_title("Raw NN Time-Avg T")

    ax_t_diff = fig.add_subplot(sub_gs[0, 2], sharex=ax_flow_fds, sharey=ax_flow_fds)
    im_td = ax_t_diff.imshow(
        err_T_mean.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="coolwarm",
        vmin=-err_T_lim,
        vmax=err_T_lim,
    )
    cbar_td = fig.colorbar(im_td, ax=ax_t_diff, fraction=0.046, pad=0.04)
    cbar_td.set_label("ΔT (K)")
    ax_t_diff.set_xlabel(f"{sl['axis1_name']} (m)")
    ax_t_diff.set_ylabel(f"{sl['axis2_name']} (m)")
    ax_t_diff.set_title("Diff (NN - FDS)")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180)
    if show:
        plt.show()

    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute (if needed), run NN inference, and plot flight + flow + T.")
    parser.add_argument("--h5", type=Path, default=None, help="Path to input .h5 case (used if cache doesn't exist or --recompute)")
    parser.add_argument("--cache", type=Path, default=Path("cache/drone_flight.pkl"), help="Path to precomputed flight cache")
    parser.add_argument("--recompute", action="store_true", help="Force recomputing the flight cache from .h5")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/best_pideeponet.pkl"))
    parser.add_argument("--save", type=Path, default=Path("eval_outputs/flight_time_avg_flow_and_T.png"))
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument("--n-points", type=int, default=64)
    parser.add_argument("--n-time-avg", type=int, default=9, help="Number of timestamps across flight window for time-average")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--slice-plane", choices=["x", "y"], default="y")
    parser.add_argument("--slice-pos", type=float, default=0.0)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    cache_path = _resolve_path(args.cache, "cache/drone_flight.pkl")
    ckpt_path = _resolve_path(args.ckpt, "checkpoints/best_pideeponet.pkl")
    save_path = _resolve_path(args.save, "eval_outputs/flight_time_avg_flow_and_T.png")

    t_start_all = time.perf_counter()
    precompute_timings = None
    cache_data = None
    cache_load_ms = 0.0

    if not args.recompute and cache_path.exists():
        t0 = time.perf_counter()
        with cache_path.open("rb") as f:
            loaded = pickle.load(f)
        cache_load_ms = (time.perf_counter() - t0) * 1000.0
        if _is_valid_time_avg_cache(loaded):
            cache_data = loaded
        else:
            print(f"Existing cache at {cache_path} uses an older format; rebuilding time-averaged cache...")

    if cache_data is None:
        h5_path = _resolve_path(args.h5, "h5_dataset") if args.h5 is not None else _find_default_h5()
        cache_data, precompute_timings = build_cache(
            h5_path=h5_path,
            cache_path=cache_path,
            duration=args.duration,
            n_points=args.n_points,
            n_time_avg=args.n_time_avg,
            seed=args.seed,
            slice_plane=args.slice_plane,
            slice_pos=args.slice_pos,
        )
        cache_load_ms = precompute_timings["precompute_total_sec"] * 1000.0

    t1 = time.perf_counter()
    params, static, ckpt_step = load_model_checkpoint(ckpt_path)
    ckpt_load_ms = (time.perf_counter() - t1) * 1000.0

    n_time_avg = int(cache_data["slice"]["n_time_avg"])
    n_spatial = len(cache_data["slice"]["c1"]) * len(cache_data["slice"]["c2"])

    @jax.jit
    def infer_flight_over_window(branch_in: jnp.ndarray, coords_all_t: jnp.ndarray):
        latent, qc_pred = encode_branch(params, branch_in)
        all_preds = jax.vmap(predict_field_si, in_axes=(None, None, None, 0))(
            params, static, latent, coords_all_t
        )
        mean_field = jnp.mean(all_preds.reshape(n_time_avg, n_spatial, 5), axis=0)
        return qc_pred, mean_field

    b_in_j = jnp.asarray(cache_data["flight"]["branch_input"])
    coords_j = jnp.asarray(cache_data["slice"]["coords_all_t"])

    t_jit = time.perf_counter()
    qc_w, field_w = infer_flight_over_window(b_in_j, coords_j)
    field_w.block_until_ready()
    jit_and_first_ms = (time.perf_counter() - t_jit) * 1000.0

    t_inf = time.perf_counter()
    qc_j, field_j = infer_flight_over_window(b_in_j, coords_j)
    field_j.block_until_ready()
    steady_inf_ms = (time.perf_counter() - t_inf) * 1000.0

    qc_np = float(np.asarray(qc_j))
    field_np = np.asarray(field_j)

    t_plot = time.perf_counter()
    plot_flight_flow_and_temp(
        cache_data=cache_data,
        pred_mean_field=field_np,
        qc_pred_kw=qc_np,
        save_path=save_path,
        show=not args.no_show,
    )
    plot_sec = time.perf_counter() - t_plot
    total_sec = time.perf_counter() - t_start_all

    print(f"Case: {cache_data['chid']} | Checkpoint: {ckpt_path} (step {ckpt_step}) | n_time_avg={n_time_avg}")
    if precompute_timings is not None:
        print(
            f"Precomputed cache -> load_h5: {precompute_timings['load_h5_sec']:.3f}s | "
            f"sample: {precompute_timings['sample_flight_sec']*1000:.2f}ms | "
            f"total precompute: {precompute_timings['precompute_total_sec']:.3f}s"
        )
    else:
        print(f"Timing -> cache load: {cache_load_ms:.2f} ms")
    print(f"Timing -> checkpoint load: {ckpt_load_ms:.2f} ms")
    print(f"Timing -> JIT compile + 1st call: {jit_and_first_ms:.2f} ms")
    print(f"Timing -> steady-state inference ({len(coords_j)} total pts across {n_time_avg} times): {steady_inf_ms:.2f} ms")
    print(f"Timing -> matplotlib plot + save: {plot_sec:.3f} s")
    print(f"Timing -> end-to-end script: {total_sec:.3f} s")


if __name__ == "__main__":
    main()