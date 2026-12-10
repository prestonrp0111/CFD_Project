from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_utils import load_h5_case, sample_drone_trajectory
from train_pideeponet import T_INF, encode_branch, predict_field_si


@jax.jit
def jit_encode_branch(params, branch_input):
    return encode_branch(params, branch_input)


@jax.jit
def jit_eval_points(params, static, branch_latent, coords_si):
    return jax.vmap(predict_field_si, in_axes=(None, None, None, 0))(
        params, static, branch_latent, coords_si
    )


def evaluate_vs_steady_state(
    params: dict,
    static: dict,
    case: dict,
    out_dir: Path,
    n_flights: int = 20,
    seed: int = 123,
) -> None:
    rng = np.random.default_rng(seed)
    iy0 = int(np.argmin(np.abs(case["y"] - 0.0)))
    y0 = float(case["y"][iy0])
    gx, gz = np.meshgrid(case["x"], case["z"], indexing="ij")  # (Nx, Nz)

    # 1. Compute steady-state (time-averaged) FDS fields across all post-spin-up frames
    u_ss = np.mean(case["u"][:, :, iy0, :], axis=0)
    v_ss = np.mean(case["v"][:, :, iy0, :], axis=0)
    w_ss = np.mean(case["w"][:, :, iy0, :], axis=0)
    T_ss = np.mean(case["T"][:, :, iy0, :], axis=0)

    # Conservative steady-state mask: strictly outside the flame buffer for ALL frames
    mask_ss = np.all(case["pde_mask"][:, :, iy0, :], axis=0)

    t_rmse_ss, u_rmse_ss = [], []
    t_rmse_inst, u_rmse_inst = [], []

    for i in range(n_flights):
        flight = sample_drone_trajectory(case, rng, duration=2.5, n_points=64, add_sensor_noise=False)
        branch_latent, q_pred = jit_encode_branch(params, jnp.asarray(flight["branch_input"]))
        q_pred = float(q_pred)

        t_end = flight["t_start"] + flight["duration"]
        it_end = int(np.argmin(np.abs(case["t"] - t_end)))
        tau_end = float(case["t"][it_end] - flight["t_start"])

        coords_slice = np.stack([
            gx.ravel(),
            np.full(gx.size, y0, dtype=np.float32),
            gz.ravel(),
            np.full(gx.size, tau_end, dtype=np.float32),
        ], axis=-1)
        preds = np.asarray(jit_eval_points(params, static, branch_latent, jnp.asarray(coords_slice)))
        preds = preds.reshape(len(case["x"]), len(case["z"]), 5)

        u_pred, v_pred, w_pred, T_pred = preds[..., 0], preds[..., 1], preds[..., 2], preds[..., 3]

        # Compare against steady-state mean
        t_rmse_ss.append(float(np.sqrt(np.mean((T_pred[mask_ss] - T_ss[mask_ss]) ** 2))))
        vel_err_ss = ((u_pred - u_ss) ** 2 + (v_pred - v_ss) ** 2 + (w_pred - w_ss) ** 2) / 3.0
        u_rmse_ss.append(float(np.sqrt(np.mean(vel_err_ss[mask_ss]))))

        # Compare against instantaneous frame on the same mask
        u_inst = case["u"][it_end, :, iy0, :]
        v_inst = case["v"][it_end, :, iy0, :]
        w_inst = case["w"][it_end, :, iy0, :]
        T_inst = case["T"][it_end, :, iy0, :]

        t_rmse_inst.append(float(np.sqrt(np.mean((T_pred[mask_ss] - T_inst[mask_ss]) ** 2))))
        vel_err_inst = ((u_pred - u_inst) ** 2 + (v_pred - v_inst) ** 2 + (w_pred - w_inst) ** 2) / 3.0
        u_rmse_inst.append(float(np.sqrt(np.mean(vel_err_inst[mask_ss]))))

        if i == 0:
            _plot_ss_comparison(
                case, flight, mask_ss, T_ss, T_pred, w_ss, w_pred,
                q_pred, out_dir / f"ss_vs_pred_{case['chid']}.png"
            )

    print(
        f"{case['chid']:22s} | "
        f"T_RMSE: {np.mean(t_rmse_inst):5.1f} K (inst) -> {np.mean(t_rmse_ss):5.1f} K (SS) | "
        f"U_RMSE: {np.mean(u_rmse_inst):4.2f} (inst) -> {np.mean(u_rmse_ss):4.2f} m/s (SS)"
    )


def _plot_ss_comparison(
    case, flight, mask_ss, T_ss, T_pred, w_ss, w_pred, q_pred, save_path: Path
) -> None:
    x, z = case["x"], case["z"]
    blocked = ~mask_ss

    cmap_T = plt.get_cmap("inferno").copy()
    cmap_T.set_bad("dimgray")
    cmap_w = plt.get_cmap("viridis").copy()
    cmap_w.set_bad("dimgray")
    cmap_err = plt.get_cmap("magma").copy()
    cmap_err.set_bad("dimgray")

    # Scale colorbar to the steady-state plume peak so magnitudes compare cleanly
    T_vmax = max(float(np.percentile(T_ss[mask_ss], 99.8)), 340.0)
    w_vmax = max(float(np.percentile(w_ss[mask_ss], 99.8)), 2.5)
    w_vmin = min(float(np.percentile(w_ss[mask_ss], 0.5)), -0.3)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)

    panels = [
        (axes[0, 0], np.ma.masked_where(blocked, T_ss), cmap_T, T_INF, T_vmax, "FDS Steady-State Mean T (K)"),
        (axes[0, 1], np.ma.masked_where(blocked, T_pred), cmap_T, T_INF, T_vmax, "PI-DeepONet Guess T (1 Flight)"),
        (axes[0, 2], np.ma.masked_where(blocked, np.abs(T_pred - T_ss)), cmap_err, 0.0, 40.0, "|Guess - SS Mean| T (K)"),
        (axes[1, 0], np.ma.masked_where(blocked, w_ss), cmap_w, w_vmin, w_vmax, "FDS Steady-State Mean w (m/s)"),
        (axes[1, 1], np.ma.masked_where(blocked, w_pred), cmap_w, w_vmin, w_vmax, "PI-DeepONet Guess w (1 Flight)"),
        (axes[1, 2], np.ma.masked_where(blocked, np.abs(w_pred - w_ss)), cmap_err, 0.0, 1.0, "|Guess - SS Mean| w (m/s)"),
    ]

    drone_x = flight["branch_input"][:, 0]
    drone_z = flight["branch_input"][:, 2]

    for ax, field, cmap, vmin, vmax, title in panels:
        im = ax.pcolormesh(x, z, field.T, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
        ax.plot(drone_x, drone_z, color="cyan", lw=1.2, alpha=0.85)
        ax.scatter(drone_x[-1], drone_z[-1], color="lime", edgecolors="black", s=35, zorder=5)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")
        fig.colorbar(im, ax=ax, shrink=0.85)

    fig.suptitle(
        f"{case['chid']} — Steady-State Mean vs. Single-Flight Prediction | "
        f"True Q={flight['q_target_kw']:.1f} kW | Pred Q={q_pred:.1f} kW (Gray = Flame Envelope)",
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

    eval_tags = ("39_kw", "39kw", "_22", "22_kw", "22kw", "33_kw_wide", "33_kw_wind")
    h5_paths = sorted(
        p for p in Path("h5_dataset").glob("*.h5")
        if not p.name.endswith(".tmp.h5") and any(t in p.stem.lower() for t in eval_tags)
    )

    print("-" * 105)
    for p in h5_paths:
        case = load_h5_case(p)
        evaluate_vs_steady_state(params, static, case, out_dir, n_flights=20)
    print("-" * 105)
    print(f"Saved steady-state comparison plots to {out_dir}/")


if __name__ == "__main__":
    main()