from pathlib import Path
import h5py
import numpy as np
from scipy.ndimage import map_coordinates


def load_h5_case(h5_path: str | Path) -> dict:
    """Load one HDF5 case into RAM for fast on-the-fly trajectory sampling."""
    with h5py.File(h5_path, "r") as hf:
        data = {
            "chid": str(hf.attrs["chid"]),
            "t": hf["t"][:].astype(np.float32),
            "x": hf["x"][:].astype(np.float32),
            "y": hf["y"][:].astype(np.float32),
            "z": hf["z"][:].astype(np.float32),
            "u": hf["u"][:].astype(np.float32),
            "v": hf["v"][:].astype(np.float32),
            "w": hf["w"][:].astype(np.float32),
            "T": hf["T"][:].astype(np.float32),
            "p": hf["p"][:].astype(np.float32),
            "rho": hf["rho"][:].astype(np.float32),
            # Float32 lets order=1 interpolation detect if ANY surrounding cell is in the flame
            "pde_mask": hf["pde_mask"][:].astype(np.float32),
            "hrr_kw": hf["hrr_kw_aligned"][:].astype(np.float32),
            "max_flame_z": float(hf.attrs.get("max_flame_z_m", 0.5)),
        }
    return data


def _interp_4d(arr: np.ndarray, idx_coords: np.ndarray) -> np.ndarray:
    """Fast 4D multilinear interpolation on uniform (Nt, Nx, Ny, Nz) grids."""
    return map_coordinates(arr, idx_coords, order=1, mode="nearest").astype(np.float32)


def sample_drone_trajectory(
    h5_data: dict,
    rng: np.random.Generator,
    duration: float = 2.5,
    n_points: int = 64,
    margin_m: float = 0.08,
    add_sensor_noise: bool = False,
    max_attempts: int = 30,
) -> dict:
    """
    Sample a synthetic drone trajectory strictly inside the non-reacting plume (pde_mask == 1).

    Keep `n_points` fixed across training batches so JAX `jit` doesn't recompile.

    Returns:
        dict with:
            - "branch_input": (n_points, 8) float32 -> [x, y, z, tau, u, v, w, T]
            - "t_start": float, physical start time in the FDS run (s)
            - "duration": float, window length (s)
            - "q_target_kw": float, mean HRR (kW) over the flight window
            - "traj_type": str, sampled flight pattern
    """
    t_grid = h5_data["t"]
    x_grid = h5_data["x"]
    y_grid = h5_data["y"]
    z_grid = h5_data["z"]

    t_min, t_max = float(t_grid[0]), float(t_grid[-1])
    if duration >= (t_max - t_min):
        raise ValueError(f"duration ({duration}s) must be < available data ({t_max - t_min:.2f}s)")

    x_lo, x_hi = float(x_grid[0]) + margin_m, float(x_grid[-1]) - margin_m
    y_lo, y_hi = float(y_grid[0]) + margin_m, float(y_grid[-1]) - margin_m
    z_lo = max(float(z_grid[0]) + margin_m, 0.25)
    z_hi = float(z_grid[-1]) - margin_m

    # Safe altitude floor above the flame tip (also allow lower orbits outside the flame radius)
    z_safe = min(h5_data["max_flame_z"] + 0.15, z_hi - 0.35)

    tau = np.linspace(0.0, duration, n_points, dtype=np.float32)
    s = tau / duration  # Normalized progress in [0, 1]

    for _ in range(max_attempts):
        t_start = float(rng.uniform(t_min, t_max - duration))
        t_traj = t_start + tau

        traj_type = str(rng.choice(["helix", "transect", "figure8"]))

        # Center trajectories around the slice midpoint (naturally tracks shifted crosswind slices)
        xc = 0.5 * (x_lo + x_hi) + rng.uniform(-0.25, 0.25)
        yc = 0.5 * (y_lo + y_hi) + rng.uniform(-0.25, 0.25)
        max_rx = 0.45 * (x_hi - x_lo)
        max_ry = 0.45 * (y_hi - y_lo)

        if traj_type == "helix":
            # Spiral orbit around the plume, climbing or descending
            radius = rng.uniform(0.25, min(0.75, max_rx, max_ry))
            theta0 = rng.uniform(0.0, 2.0 * np.pi)
            turns = rng.uniform(0.6, 1.4) * rng.choice([-1.0, 1.0])
            theta = theta0 + 2.0 * np.pi * turns * s

            x_traj = xc + radius * np.cos(theta)
            y_traj = yc + radius * np.sin(theta)
            # If radius is wide, allow flying lower alongside the flame; otherwise stay above flame
            z_floor = z_lo if radius > 0.45 else z_safe
            z0 = rng.uniform(z_floor, z_hi - 0.2)
            z1 = np.clip(z0 + rng.uniform(-0.8, 0.8), z_floor, z_hi)
            z_traj = z0 + (z1 - z0) * s

        elif traj_type == "transect":
            # Straight or gently curved pass through the plume
            angle = rng.uniform(0.0, 2.0 * np.pi)
            span = rng.uniform(0.8, min(1.6, x_hi - x_lo, y_hi - y_lo))
            dx_half = 0.5 * span * np.cos(angle)
            dy_half = 0.5 * span * np.sin(angle)
            curve = rng.uniform(-0.2, 0.2) * np.sin(np.pi * s)

            x_traj = xc + np.linspace(-dx_half, dx_half, n_points) - curve * np.sin(angle)
            y_traj = yc + np.linspace(-dy_half, dy_half, n_points) + curve * np.cos(angle)
            z0 = rng.uniform(z_safe, z_hi)
            z1 = np.clip(z0 + rng.uniform(-0.5, 0.5), z_safe, z_hi)
            z_traj = z0 + (z1 - z0) * s

        else:  # figure8
            # Lissajous / figure-8 sweep across the plume
            ax = rng.uniform(0.35, min(0.75, max_rx))
            ay = rng.uniform(0.35, min(0.75, max_ry))
            phi = rng.uniform(0.0, 2.0 * np.pi)
            rot = rng.uniform(0.0, np.pi)

            u_loc = ax * np.sin(2.0 * np.pi * s + phi)
            v_loc = ay * np.sin(4.0 * np.pi * s + phi)
            x_traj = xc + u_loc * np.cos(rot) - v_loc * np.sin(rot)
            y_traj = yc + u_loc * np.sin(rot) + v_loc * np.cos(rot)
            z0 = rng.uniform(z_safe, z_hi)
            z_traj = np.clip(z0 + rng.uniform(-0.3, 0.3) * np.sin(2.0 * np.pi * s), z_safe, z_hi)

        # Keep strictly within domain bounds
        if (
            np.any(x_traj < x_lo) or np.any(x_traj > x_hi)
            or np.any(y_traj < y_lo) or np.any(y_traj > y_hi)
            or np.any(z_traj < z_lo) or np.any(z_traj > z_hi)
        ):
            continue

        # Convert physical coordinates to continuous grid indices for map_coordinates
        it = (t_traj - t_grid[0]) / (t_grid[-1] - t_grid[0]) * (len(t_grid) - 1)
        ix = (x_traj - x_grid[0]) / (x_grid[-1] - x_grid[0]) * (len(x_grid) - 1)
        iy = (y_traj - y_grid[0]) / (y_grid[-1] - y_grid[0]) * (len(y_grid) - 1)
        iz = (z_traj - z_grid[0]) / (z_grid[-1] - z_grid[0]) * (len(z_grid) - 1)
        idx_coords = np.vstack([it, ix, iy, iz])

        # Verify ALL 16 surrounding 4D grid vertices are outside the flame zone
        valid_mask = _interp_4d(h5_data["pde_mask"], idx_coords)
        if np.all(valid_mask >= 0.999):
            u_obs = _interp_4d(h5_data["u"], idx_coords)
            v_obs = _interp_4d(h5_data["v"], idx_coords)
            w_obs = _interp_4d(h5_data["w"], idx_coords)
            T_obs = _interp_4d(h5_data["T"], idx_coords)

            if add_sensor_noise:
                u_obs += rng.normal(0.0, 0.05, size=n_points).astype(np.float32)
                v_obs += rng.normal(0.0, 0.05, size=n_points).astype(np.float32)
                w_obs += rng.normal(0.0, 0.05, size=n_points).astype(np.float32)
                T_obs += rng.normal(0.0, 0.5, size=n_points).astype(np.float32)

            branch_input = np.stack(
                [x_traj, y_traj, z_traj, tau, u_obs, v_obs, w_obs, T_obs], axis=-1
            ).astype(np.float32)

            # Target HRR averaged over the exact flight window
            win_idx = (t_grid >= t_start) & (t_grid <= t_start + duration)
            q_target = float(np.mean(h5_data["hrr_kw"][win_idx]))

            return {
                "branch_input": branch_input,
                "t_start": t_start,
                "duration": duration,
                "q_target_kw": q_target,
                "traj_type": traj_type,
            }

    raise RuntimeError(
        f"[{h5_data['chid']}] Failed to find a flame-free trajectory after {max_attempts} attempts."
    )