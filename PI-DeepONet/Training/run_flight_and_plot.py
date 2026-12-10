from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

from train_pideeponet import T_INF, encode_branch, predict_field_si


def load_model_checkpoint(ckpt_path: Path) -> tuple[dict, dict, int]:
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
    T: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, str]:
    if plane == "y":
        c1_vel, c2_vel = u, w
        label_1, label_2 = "u (m/s)", "w (m/s)"
    else:
        c1_vel, c2_vel = v, w
        label_1, label_2 = "v (m/s)", "w (m/s)"
    speed_2d = np.hypot(c1_vel, c2_vel)
    return speed_2d, c1_vel, c2_vel, T, label_1, label_2


def plot_3d_and_2d_flow(
    cache_data: dict,
    pred_field: np.ndarray,
    qc_pred_kw: float,
    save_path: Path | None = None,
    show: bool = True,
) -> plt.Figure:
    flight = cache_data["flight"]
    branch = flight["branch_input"]  # (N, 8): [x, y, z, tau, u, v, w, T]
    x, y, z, tau, u_d, v_d, w_d, T_d = branch.T

    sl = cache_data["slice"]
    n1, n2 = len(sl["c1"]), len(sl["c2"])
    grid_pred = pred_field.reshape(n1, n2, 5)

    pred_speed, pred_v1, pred_v2, pred_T, label_1, label_2 = _extract_inplane_flow(
        sl["plane"],
        grid_pred[..., 0],
        grid_pred[..., 1],
        grid_pred[..., 2],
        grid_pred[..., 3],
    )
    fds_speed, fds_v1, fds_v2, fds_T, _, _ = _extract_inplane_flow(
        sl["plane"],
        sl["gt_u"],
        sl["gt_v"],
        sl["gt_w"],
        sl["gt_T"],
    )

    # Shared color scales across FDS and PI-DeepONet for a fair side-by-side comparison
    speed_vmax = max(
        float(np.percentile(fds_speed, 99)),
        float(np.percentile(pred_speed, 99)),
        0.5,
    )
    t_vmax = max(
        float(np.percentile(fds_T, 99)),
        float(np.percentile(pred_T, 99)),
        float(T_INF) + 10.0,
    )
    t_levels = np.linspace(float(T_INF) + 5.0, t_vmax, 6)

    c1_2d, c2_2d = np.meshgrid(sl["c1"], sl["c2"], indexing="ij")
    extent = [float(sl["c1"][0]), float(sl["c1"][-1]), float(sl["c2"][0]), float(sl["c2"][-1])]
    d_c1 = x if sl["axis1_name"] == "x" else y
    d_c2 = z
    step1 = max(1, n1 // 20)
    step2 = max(1, n2 // 20)

    fig = plt.figure(figsize=(19.5, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.15])

    # ==================== PANEL 1: 3D DRONE TRAJECTORY ====================
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")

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

    cbar3d = fig.colorbar(lc, ax=ax3d, shrink=0.72, pad=0.08)
    cbar3d.set_label("Drone T (K)")

    ax3d.set_xlim(*cache_data["bounds"]["x"])
    ax3d.set_ylim(*cache_data["bounds"]["y"])
    ax3d.set_zlim(*cache_data["bounds"]["z"])
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title(
        f"3D Drone Flight ({flight['traj_type']}) | Pred Qc={qc_pred_kw:.1f} kW (True {flight['q_target_kw']:.1f} kW)"
    )
    ax3d.legend(loc="upper left", fontsize=8)

    # ==================== PANEL 2: FDS GROUND-TRUTH 2D FLOW ====================
    ax_fds = fig.add_subplot(gs[0, 1])
    im_fds = ax_fds.imshow(
        fds_speed.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=speed_vmax,
    )
    cbar_fds = fig.colorbar(im_fds, ax=ax_fds, fraction=0.046, pad=0.04)
    cbar_fds.set_label(f"In-plane Speed |({label_1}, {label_2})| (m/s)")

    cs_fds = ax_fds.contour(c1_2d, c2_2d, fds_T, levels=t_levels, colors="crimson", linewidths=1.1, alpha=0.85)
    ax_fds.clabel(cs_fds, inline=True, fontsize=7.5, fmt="%.0fK")
    ax_fds.quiver(
        c1_2d[::step1, ::step2],
        c2_2d[::step1, ::step2],
        fds_v1[::step1, ::step2],
        fds_v2[::step1, ::step2],
        color="black",
        alpha=0.75,
        scale_units="xy",
    )
    ax_fds.plot(d_c1, d_c2, color="lime", lw=1.8, ls="--", label="Drone Path (projected)")
    ax_fds.legend(loc="upper right", fontsize=8.5)
    ax_fds.set_xlabel(f"{sl['axis1_name']} (m)")
    ax_fds.set_ylabel(f"{sl['axis2_name']} (m)")
    ax_fds.set_title(
        f"FDS Ground Truth ({sl['plane']}={sl['pos']:.2f} m, t={cache_data['t_abs_eval']:.2f}s)"
    )

    # ==================== PANEL 3: PI-DEEPONET PREDICTED 2D FLOW ====================
    ax_pred = fig.add_subplot(gs[0, 2], sharex=ax_fds, sharey=ax_fds)
    im_pred = ax_pred.imshow(
        pred_speed.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=speed_vmax,
    )
    cbar_pred = fig.colorbar(im_pred, ax=ax_pred, fraction=0.046, pad=0.04)
    cbar_pred.set_label(f"In-plane Speed |({label_1}, {label_2})| (m/s)")

    cs_pred = ax_pred.contour(c1_2d, c2_2d, pred_T, levels=t_levels, colors="crimson", linewidths=1.1, alpha=0.85)
    ax_pred.clabel(cs_pred, inline=True, fontsize=7.5, fmt="%.0fK")
    ax_pred.quiver(
        c1_2d[::step1, ::step2],
        c2_2d[::step1, ::step2],
        pred_v1[::step1, ::step2],
        pred_v2[::step1, ::step2],
        color="black",
        alpha=0.75,
        scale_units="xy",
    )
    ax_pred.plot(d_c1, d_c2, color="lime", lw=1.8, ls="--", label="Drone Path (projected)")
    ax_pred.legend(loc="upper right", fontsize=8.5)
    ax_pred.set_xlabel(f"{sl['axis1_name']} (m)")
    ax_pred.set_ylabel(f"{sl['axis2_name']} (m)")
    ax_pred.set_title(
        f"PI-DeepONet Pred ({sl['plane']}={sl['pos']:.2f} m, τ={cache_data['tau_eval']:.2f}s)"
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180)
    if show:
        plt.show()

    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run precomputed drone flight through PI-DeepONet and plot.")
    parser.add_argument("--cache", type=Path, default=Path("cache/drone_flight.pkl"))
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/best_pideeponet.pkl"))
    parser.add_argument("--save", type=Path, default=Path("eval_outputs/flight_3d_and_2d_flow.png"))
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    t_start_all = time.perf_counter()

    t0 = time.perf_counter()
    with args.cache.open("rb") as f:
        cache_data = pickle.load(f)
    cache_load_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    params, static, ckpt_step = load_model_checkpoint(args.ckpt)
    ckpt_load_sec = time.perf_counter() - t1

    @jax.jit
    def infer_one_flight(branch_in: jnp.ndarray, slice_coords: jnp.ndarray):
        latent, qc_pred = encode_branch(params, branch_in)
        field_pred = jax.vmap(predict_field_si, in_axes=(None, None, None, 0))(
            params, static, latent, slice_coords
        )
        return qc_pred, field_pred

    b_in_j = jnp.asarray(cache_data["flight"]["branch_input"])
    coords_j = jnp.asarray(cache_data["slice"]["coords"])

    t_jit = time.perf_counter()
    qc_w, field_w = infer_one_flight(b_in_j, coords_j)
    field_w.block_until_ready()
    jit_and_first_run_sec = time.perf_counter() - t_jit

    t_inf = time.perf_counter()
    qc_j, field_j = infer_one_flight(b_in_j, coords_j)
    field_j.block_until_ready()
    steady_inf_ms = (time.perf_counter() - t_inf) * 1000.0

    qc_np = float(np.asarray(qc_j))
    field_np = np.asarray(field_j)

    t_plot = time.perf_counter()
    plot_3d_and_2d_flow(
        cache_data=cache_data,
        pred_field=field_np,
        qc_pred_kw=qc_np,
        save_path=args.save,
        show=not args.no_show,
    )
    plot_sec = time.perf_counter() - t_plot
    total_sec = time.perf_counter() - t_start_all

    print(f"Case: {cache_data['chid']} | Checkpoint: {args.ckpt} (step {ckpt_step})")
    print(f"Timing -> cache load: {cache_load_sec*1000:.2f} ms")
    print(f"Timing -> checkpoint load: {ckpt_load_sec*1000:.2f} ms")
    print(f"Timing -> JIT compile + 1st call: {jit_and_first_run_sec*1000:.2f} ms")
    print(f"Timing -> steady-state inference ({len(coords_j)} slice pts): {steady_inf_ms:.2f} ms")
    print(f"Timing -> matplotlib plot + save: {plot_sec:.3f} s")
    print(f"Timing -> end-to-end script: {total_sec:.3f} s")


if __name__ == "__main__":
    main()