from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

# Assumes load_h5_case and sample_drone_trajectory are imported from your sampler module
from sample_drone_trajectory import sample_drone_trajectory, load_h5_case


def plot_drone_flight(
    h5_data: dict,
    sample: dict,
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """
    Visualize a sampled 3D drone trajectory colored by temperature alongside its sensor time series.
    """
    branch = sample["branch_input"]  # (N, 8): [x, y, z, tau, u, v, w, T]
    x, y, z, tau, u, v, w, T = branch.T
    speed = np.sqrt(u**2 + v**2 + w**2)

    fig = plt.figure(figsize=(14, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0])

    # ==================== LEFT: 3D TRAJECTORY + FLAME MASK ====================
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")

    # 1. Plot the blocked-out flame zone (where pde_mask == 0 above z = 0) at mid-flight
    t_mid = sample["t_start"] + 0.5 * sample["duration"]
    it_mid = int(np.argmin(np.abs(h5_data["t"] - t_mid)))
    blocked = h5_data["pde_mask"][it_mid] < 0.5
    ix, iy, iz = np.where(blocked)
    zf = h5_data["z"][iz]
    above_floor = zf > 0.0
    if np.any(above_floor):
        ax3d.scatter(
            h5_data["x"][ix[above_floor]],
            h5_data["y"][iy[above_floor]],
            zf[above_floor],
            color="orangered",
            alpha=0.10,
            s=10,
            depthshade=False,
            label="Blocked Flame Buffer",
        )

    # 2. Build continuous 3D line segments colored by Temperature
    points = np.column_stack([x, y, z]).reshape(-1, 1, 3)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    T_seg = 0.5 * (T[:-1] + T[1:])

    norm = plt.Normalize(vmin=293.15, vmax=max(float(T.max()), 310.0))
    lc = Line3DCollection(segments, cmap="inferno", norm=norm, linewidths=3.0)
    lc.set_array(T_seg)
    ax3d.add_collection3d(lc)

    # Overlay discrete sample points + Start / End markers
    ax3d.scatter(x, y, z, c=T, cmap="inferno", norm=norm, s=16, alpha=0.85)
    ax3d.scatter(x[0], y[0], z[0], color="limegreen", edgecolors="black", s=70, zorder=10, label="Start (τ=0)")
    ax3d.scatter(x[-1], y[-1], z[-1], color="cyan", edgecolors="black", marker="^", s=80, zorder=10, label=f"End (τ={sample['duration']:.1f}s)")

    cbar = fig.colorbar(lc, ax=ax3d, shrink=0.68, pad=0.08)
    cbar.set_label("Measured Temperature T (K)")

    ax3d.set_xlim(float(h5_data["x"][0]), float(h5_data["x"][-1]))
    ax3d.set_ylim(float(h5_data["y"][0]), float(h5_data["y"][-1]))
    ax3d.set_zlim(0.0, float(h5_data["z"][-1]))
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title(
        f"{h5_data['chid']} | {sample['traj_type'].upper()} "
        f"(t={sample['t_start']:.2f}–{sample['t_start'] + sample['duration']:.2f}s, Q={sample['q_target_kw']:.1f} kW)"
    )
    ax3d.legend(loc="upper left", fontsize=8.5)

    # ==================== TOP-RIGHT: TEMPERATURE READOUT ====================
    ax_T = fig.add_subplot(gs[0, 1])
    ax_T.plot(tau, T, color="crimson", lw=2.0, label="Drone T (K)")
    ax_T.axhline(293.15, color="gray", ls="--", lw=1.0, label="Ambient (293.15 K)")
    ax_T.set_ylabel("Temperature (K)")
    ax_T.set_title("Drone Sensor Stream")
    ax_T.grid(True, alpha=0.3)
    ax_T.legend(loc="upper right", fontsize=8.5)

    # ==================== BOTTOM-RIGHT: VELOCITY READOUTS ====================
    ax_vel = fig.add_subplot(gs[1, 1], sharex=ax_T)
    ax_vel.plot(tau, u, label="u (m/s)", lw=1.6)
    ax_vel.plot(tau, v, label="v (m/s)", lw=1.6)
    ax_vel.plot(tau, w, label="w (m/s)", lw=2.0)
    ax_vel.plot(tau, speed, color="black", ls=":", lw=1.3, label="|U| (m/s)")
    ax_vel.axhline(0.0, color="gray", lw=0.8)
    ax_vel.set_xlabel("Flight Window Time τ (s)")
    ax_vel.set_ylabel("Velocity (m/s)")
    ax_vel.grid(True, alpha=0.3)
    ax_vel.legend(loc="upper right", ncol=2, fontsize=8.5)

    if save_path is not None:
        fig.savefig(save_path, dpi=180)
    if show:
        plt.show()

    return fig


def plot_flight_gallery(h5_data: dict, n_flights: int = 3, seed: int = 42) -> None:
    """Quickly inspect multiple random trajectories from a single FDS case."""
    rng = np.random.default_rng(seed)
    for i in range(n_flights):
        sample = sample_drone_trajectory(h5_data, rng, duration=2.5, n_points=64)
        plot_drone_flight(h5_data, sample, save_path=f"sample_flight_{i+1}.png", show=True)


if __name__ == "__main__":
    # Example usage with one of your extracted HDF5 runs
    h5_files = sorted(Path("h5_dataset").glob("*.h5"))
    if not h5_files:
        raise FileNotFoundError("No .h5 files found in h5_dataset/")

    case_data = load_h5_case(h5_files[0])
    plot_flight_gallery(case_data, n_flights=3, seed=7)