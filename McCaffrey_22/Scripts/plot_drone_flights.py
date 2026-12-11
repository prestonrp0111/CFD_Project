from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

from sample_drone_trajectory import load_h5_case, sample_drone_trajectory


def plot_drone_flight(
    h5_data: dict,
    sample: dict,
    save_path: str | Path | None = None,
    show: bool = True,
    t_vmax: float | None = None,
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

  vmax = t_vmax if t_vmax is not None else max(float(T.max()), 310.0)
  norm = plt.Normalize(vmin=293.15, vmax=vmax)
  lc = Line3DCollection(segments, cmap="inferno", norm=norm, linewidths=3.0)
  lc.set_array(T_seg)
  ax3d.add_collection3d(lc)

  # Overlay discrete sample points + Start / End markers
  ax3d.scatter(x, y, z, c=T, cmap="inferno", norm=norm, s=16, alpha=0.85)
  ax3d.scatter(
      x[0],
      y[0],
      z[0],
      color="limegreen",
      edgecolors="black",
      s=70,
      zorder=10,
      label="Start (τ=0)",
  )
  ax3d.scatter(
      x[-1],
      y[-1],
      z[-1],
      color="cyan",
      edgecolors="black",
      marker="^",
      s=80,
      zorder=10,
      label=f"End (τ={sample['duration']:.1f}s)",
  )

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
      f"(t={sample['t_start']:.2f}–{sample['t_start'] + sample['duration']:.2f}s,"
      f" Q={sample['q_target_kw']:.1f} kW)"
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
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180)
  if show:
    plt.show()
  else:
    plt.close(fig)

  return fig


def plot_flight_gallery(
    h5_data: dict,
    n_flights: int = 3,
    seed: int = 42,
    out_dir: str | Path = "flight_plots",
    show: bool = True,
    t_vmax: float | None = None,
) -> None:
  """Inspect multiple random trajectories from a single FDS case."""
  rng = np.random.default_rng(seed)
  chid = str(h5_data.get("chid", "case"))
  out_dir = Path(out_dir)

  for i in range(n_flights):
    sample = sample_drone_trajectory(h5_data, rng, duration=2.5, n_points=64)
    save_file = out_dir / f"{chid}_flight_{i+1}.png"
    plot_drone_flight(
        h5_data,
        sample,
        save_path=save_file,
        show=show,
        t_vmax=t_vmax,
    )
    print(f"Saved {save_file}")


def find_mccaffrey_cases(h5_dir: str | Path = "h5_dataset") -> dict[str, Path]:
  """Locate the McCaffrey 22 kW and 45 kW HDF5 files in h5_dir."""
  h5_dir = Path(h5_dir)
  all_h5 = sorted(h5_dir.glob("*.h5"))
  if not all_h5:
    raise FileNotFoundError(f"No .h5 files found in {h5_dir.resolve()}")

  targets = {"22kW": None, "45kW": None}
  for f in all_h5:
    name = f.stem.lower()
    if "mccaffrey" in name and "22" in name:
      targets["22kW"] = f
    elif "mccaffrey" in name and "45" in name:
      targets["45kW"] = f

  found = {k: v for k, v in targets.items() if v is not None}
  if not found:
    raise FileNotFoundError(
        f"No McCaffrey 22 or 45 .h5 files matched in {h5_dir.resolve()}. "
        f"Found: {[f.name for f in all_h5]}"
    )
  return found


if __name__ == "__main__":
  cases = find_mccaffrey_cases("h5_dataset")

  for label, h5_path in cases.items():
    print(f"\n=== Plotting {label}: {h5_path.name} ===")
    case_data = load_h5_case(h5_path)
    plot_flight_gallery(
        case_data,
        n_flights=3,
        seed=7,
        out_dir=Path("flight_plots") / label,
        show=True,  # Set to False for batch saving without pop-up windows
        t_vmax=None,  # Set e.g. t_vmax=500.0 to lock the colorbar across 22 kW & 45 kW
    )