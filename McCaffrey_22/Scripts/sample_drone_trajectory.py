from pathlib import Path
import re
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def _get_dataset(f: h5py.File, candidates: tuple[str, ...], required: bool = True):
    """Return the first matching dataset from a list of candidate names."""
    for name in candidates:
        if name in f:
            return np.asarray(f[name][...], dtype=np.float32)
    if required:
        raise KeyError(
            f"None of {candidates} found in {f.filename}. "
            f"Available keys: {list(f.keys())}"
        )
    return None


def _infer_q_kw(f: h5py.File, chid: str) -> float:
    """Read fire HRR (kW) from HDF5 attributes/datasets, or parse from case name."""
    for key in ("q_target_kw", "q_kw", "Q_kW", "hrr_kw", "HRR"):
        if key in f.attrs:
            return float(f.attrs[key])
        if key in f:
            arr = np.asarray(f[key][...], dtype=np.float32)
            return float(np.mean(arr))
    match = re.search(r"(\d+(?:\.\d+)?)\s*_?k?w", chid, re.IGNORECASE)
    if match:
        return float(match.group(1))
    nums = re.findall(r"\d+", chid)
    return float(nums[0]) if nums else 0.0


def load_h5_case(h5_path: str | Path) -> dict:
    """Load an extracted 4D FDS HDF5 case for drone trajectory sampling."""
    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as f:
        chid = str(f.attrs.get("chid", h5_path.stem))
        t = _get_dataset(f, ("t", "time", "times"))
        x = _get_dataset(f, ("x", "X"))
        y = _get_dataset(f, ("y", "Y"))
        z = _get_dataset(f, ("z", "Z"))

        u = _get_dataset(f, ("u", "U", "u_vel", "vel_u"))
        v = _get_dataset(f, ("v", "V", "v_vel", "vel_v"))
        w = _get_dataset(f, ("w", "W", "w_vel", "vel_w"))
        T = _get_dataset(f, ("T", "temp", "tmp", "temperature"))
        pde_mask = _get_dataset(f, ("pde_mask", "mask", "valid_mask"), required=False)

        # Convert Celsius to Kelvin if needed (plot_drone_flights expects K)
        if np.nanmedian(T) < 150.0:
            T = T + 273.15

        # Fallback flame buffer mask if not stored in the .h5 file
        if pde_mask is None:
            pde_mask = (T < 600.0).astype(np.float32)

        q_kw = _infer_q_kw(f, chid)

    return {
        "chid": chid,
        "q_kw": q_kw,
        "t": t,
        "x": x,
        "y": y,
        "z": z,
        "u": u,
        "v": v,
        "w": w,
        "T": T,
        "pde_mask": pde_mask,
    }


def _generate_path(
    traj_type: str,
    tau: np.ndarray,
    bounds: dict[str, tuple[float, float]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a smooth 3D drone flight path (x, y, z) inside the domain."""
    s = tau / max(float(tau[-1]), 1e-6)  # normalized time in [0, 1]
    x_min, x_max = bounds["x"]
    y_min, y_max = bounds["y"]
    z_min, z_max = bounds["z"]

    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    max_r = 0.42 * min(x_max - x_min, y_max - y_min)
    r = rng.uniform(0.35 * max_r, 0.90 * max_r)
    phi0 = rng.uniform(0.0, 2.0 * np.pi)
    direction = rng.choice([-1.0, 1.0])

    if traj_type == "orbit":
        theta = phi0 + direction * 2.0 * np.pi * s
        x = cx + r * np.cos(theta)
        y = cy + r * np.sin(theta)
        z0 = rng.uniform(z_min + 0.15 * (z_max - z_min), z_max - 0.15 * (z_max - z_min))
        z = np.full_like(s, z0)

    elif traj_type == "helix":
        theta = phi0 + direction * 2.5 * np.pi * s
        x = cx + r * np.cos(theta)
        y = cy + r * np.sin(theta)
        z_start = rng.uniform(z_min + 0.10 * (z_max - z_min), z_min + 0.35 * (z_max - z_min))
        z_end = rng.uniform(z_min + 0.65 * (z_max - z_min), z_max - 0.10 * (z_max - z_min))
        z = np.linspace(z_start, z_end, len(s)) if rng.random() > 0.5 else np.linspace(z_end, z_start, len(s))

    elif traj_type == "figure8":
        theta = phi0 + 2.0 * np.pi * s
        x = cx + r * np.sin(theta)
        y = cy + 0.7 * r * np.sin(2.0 * theta)
        z_mid = rng.uniform(z_min + 0.25 * (z_max - z_min), z_max - 0.25 * (z_max - z_min))
        z = z_mid + 0.10 * (z_max - z_min) * np.sin(2.0 * np.pi * s)

    else:  # transect
        angle = rng.uniform(0.0, 2.0 * np.pi)
        offset = rng.uniform(-0.5 * max_r, 0.5 * max_r)
        along = np.linspace(-max_r, max_r, len(s))
        x = cx + along * np.cos(angle) - offset * np.sin(angle)
        y = cy + along * np.sin(angle) + offset * np.cos(angle)
        z_start = rng.uniform(z_min + 0.15 * (z_max - z_min), z_max - 0.15 * (z_max - z_min))
        z_end = rng.uniform(z_min + 0.15 * (z_max - z_min), z_max - 0.15 * (z_max - z_min))
        z = np.linspace(z_start, z_end, len(s))

    x = np.clip(x, x_min, x_max)
    y = np.clip(y, y_min, y_max)
    z = np.clip(z, z_min, z_max)
    return x, y, z


def sample_drone_trajectory(
    h5_data: dict,
    rng: np.random.Generator,
    duration: float = 2.5,
    n_points: int = 64,
    traj_type: str | None = None,
    max_attempts: int = 50,
) -> dict:
    """
    Sample a valid 3D drone trajectory outside the flame buffer and extract
    the exact interpolated sensor stream [x, y, z, tau, u, v, w, T].
    """
    t = h5_data["t"]
    x_grid, y_grid, z_grid = h5_data["x"], h5_data["y"], h5_data["z"]

    t_span = float(t[-1] - t[0])
    duration = min(float(duration), max(t_span, 1e-3))

    # Keep a small margin inside the domain boundaries
    pad_x = 0.05 * float(x_grid[-1] - x_grid[0])
    pad_y = 0.05 * float(y_grid[-1] - y_grid[0])
    z_floor = max(float(z_grid[0]), 0.05)
    bounds = {
        "x": (float(x_grid[0]) + pad_x, float(x_grid[-1]) - pad_x),
        "y": (float(y_grid[0]) + pad_y, float(y_grid[-1]) - pad_y),
        "z": (z_floor, float(z_grid[-1]) - 0.05 * float(z_grid[-1] - z_floor)),
    }

    grid = (t, x_grid, y_grid, z_grid)
    interp_mask = RegularGridInterpolator(grid, h5_data["pde_mask"], bounds_error=False, fill_value=0.0)
    interp_u = RegularGridInterpolator(grid, h5_data["u"], bounds_error=False, fill_value=None)
    interp_v = RegularGridInterpolator(grid, h5_data["v"], bounds_error=False, fill_value=None)
    interp_w = RegularGridInterpolator(grid, h5_data["w"], bounds_error=False, fill_value=None)
    interp_T = RegularGridInterpolator(grid, h5_data["T"], bounds_error=False, fill_value=None)

    tau = np.linspace(0.0, duration, n_points, dtype=np.float32)
    traj_choices = ("orbit", "helix", "figure8", "transect")

    best_candidate = None
    best_valid_frac = -1.0

    for _ in range(max_attempts):
        chosen_type = traj_type or str(rng.choice(traj_choices))
        t_start = float(rng.uniform(float(t[0]), max(float(t[-1]) - duration, float(t[0]))))
        t_abs = t_start + tau

        x, y, z = _generate_path(chosen_type, tau, bounds, rng)
        query_pts = np.column_stack([t_abs, x, y, z])

        mask_vals = interp_mask(query_pts)
        valid_frac = float(np.mean(mask_vals >= 0.5))

        if valid_frac > best_valid_frac:
            best_valid_frac = valid_frac
            best_candidate = (chosen_type, t_start, x, y, z, query_pts)

        if valid_frac == 1.0:
            break

    chosen_type, t_start, x, y, z, query_pts = best_candidate

    u = interp_u(query_pts)
    v = interp_v(query_pts)
    w = interp_w(query_pts)
    T = interp_T(query_pts)

    branch_input = np.column_stack([x, y, z, tau, u, v, w, T]).astype(np.float32)

    return {
        "branch_input": branch_input,
        "t_start": t_start,
        "duration": duration,
        "traj_type": chosen_type,
        "q_target_kw": float(h5_data["q_kw"]),
    }