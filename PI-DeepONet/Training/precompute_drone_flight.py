from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import time

import numpy as np

from sample_drone_trajectory import load_h5_case, sample_drone_trajectory


def precompute_flight(
    h5_path: Path,
    out_path: Path,
    duration: float = 2.5,
    n_points: int = 64,
    seed: int = 42,
    slice_plane: str = "y",
    slice_pos: float = 0.0,
    tau_eval: float | None = None,
) -> dict:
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

    eval_tau = float(duration if tau_eval is None else np.clip(tau_eval, 0.0, duration))
    t_grid = h5_data["t"]
    x_grid = h5_data["x"]
    y_grid = h5_data["y"]
    z_grid = h5_data["z"]

    t_abs = flight["t_start"] + eval_tau
    it = int(np.argmin(np.abs(t_grid - t_abs)))
    it_mid = int(np.argmin(np.abs(t_grid - (flight["t_start"] + 0.5 * duration))))

    # Extract a 2D cross-section (default y = 0 -> (x, z) plane) for ground-truth comparison
    if slice_plane == "y":
        idx_slice = int(np.argmin(np.abs(y_grid - slice_pos)))
        axis1_name, axis2_name = "x", "z"
        c1, c2 = x_grid, z_grid
        g1, g2 = np.meshgrid(c1, c2, indexing="ij")
        slice_coords = np.stack(
            [
                g1.ravel(),
                np.full(g1.size, float(y_grid[idx_slice]), dtype=np.float32),
                g2.ravel(),
                np.full(g1.size, eval_tau, dtype=np.float32),
            ],
            axis=-1,
        ).astype(np.float32)
        gt_u = h5_data["u"][it, :, idx_slice, :].copy()
        gt_v = h5_data["v"][it, :, idx_slice, :].copy()
        gt_w = h5_data["w"][it, :, idx_slice, :].copy()
        gt_T = h5_data["T"][it, :, idx_slice, :].copy()
        gt_mask = (h5_data["pde_mask"][it, :, idx_slice, :] >= 0.5).copy()
        slice_actual_pos = float(y_grid[idx_slice])
    elif slice_plane == "x":
        idx_slice = int(np.argmin(np.abs(x_grid - slice_pos)))
        axis1_name, axis2_name = "y", "z"
        c1, c2 = y_grid, z_grid
        g1, g2 = np.meshgrid(c1, c2, indexing="ij")
        slice_coords = np.stack(
            [
                np.full(g1.size, float(x_grid[idx_slice]), dtype=np.float32),
                g1.ravel(),
                g2.ravel(),
                np.full(g1.size, eval_tau, dtype=np.float32),
            ],
            axis=-1,
        ).astype(np.float32)
        gt_u = h5_data["u"][it, idx_slice, :, :].copy()
        gt_v = h5_data["v"][it, idx_slice, :, :].copy()
        gt_w = h5_data["w"][it, idx_slice, :, :].copy()
        gt_T = h5_data["T"][it, idx_slice, :, :].copy()
        gt_mask = (h5_data["pde_mask"][it, idx_slice, :, :] >= 0.5).copy()
        slice_actual_pos = float(x_grid[idx_slice])
    else:
        raise ValueError("slice_plane must be 'x' or 'y'")

    # Sparse flame-buffer points at mid-flight for fast 3D context plotting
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
        "tau_eval": eval_tau,
        "t_abs_eval": float(t_grid[it]),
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
            "coords": slice_coords,
            "gt_u": gt_u.astype(np.float32),
            "gt_v": gt_v.astype(np.float32),
            "gt_w": gt_w.astype(np.float32),
            "gt_T": gt_T.astype(np.float32),
            "gt_mask": gt_mask,
        },
        "precompute_timings_sec": {
            "load_h5": load_sec,
            "sample_flight": sample_sec,
            "total": time.perf_counter() - t_all,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute drone flight and 2D slice data.")
    parser.add_argument("--h5", type=Path, default=None, help="Path to input .h5 case")
    parser.add_argument("--out", type=Path, default=Path("cache/drone_flight.pkl"), help="Output .pkl path")
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument("--n-points", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--slice-plane", choices=["x", "y"], default="y")
    parser.add_argument("--slice-pos", type=float, default=0.0)
    parser.add_argument("--tau-eval", type=float, default=None)
    args = parser.parse_args()

    h5_path = args.h5
    if h5_path is None:
        h5_files = [p for p in sorted(Path("h5_dataset").glob("*.h5")) if not p.name.endswith(".tmp.h5")]
        if not h5_files:
            raise FileNotFoundError("No .h5 files found in h5_dataset/. Pass --h5 explicitly.")
        h5_path = h5_files[0]

    data = precompute_flight(
        h5_path=h5_path,
        out_path=args.out,
        duration=args.duration,
        n_points=args.n_points,
        seed=args.seed,
        slice_plane=args.slice_plane,
        slice_pos=args.slice_pos,
        tau_eval=args.tau_eval,
    )
    tm = data["precompute_timings_sec"]
    print(f"Saved precomputed flight to {args.out}")
    print(
        f"Precompute timing -> load_h5: {tm['load_h5']:.3f}s | "
        f"sample_flight: {tm['sample_flight']*1000:.2f}ms | total: {tm['total']:.3f}s"
    )


if __name__ == "__main__":
    main()