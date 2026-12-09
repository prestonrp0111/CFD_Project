import csv
import gc
import sys
from pathlib import Path
import numpy as np
import fdsreader

SIM_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("CERTEC_04_D3")
OUT_NPZ = SIM_DIR / "steady_plume_3d.npz"

# Set to None to auto-use the second half of the simulation as the quasi-steady window
T_MIN = None
T_MAX = None

TARGET_VARS = [
    "U-VELOCITY",
    "V-VELOCITY",
    "W-VELOCITY",
    "TEMPERATURE",
    "DENSITY",
    "PRESSURE",
    "HRRPUV",
    "VISCOSITY",
]
CP_AIR = 1.005  # kJ/(kg*K), gives Q_c directly in kW


def read_hrr_csv(sim_dir: Path):
    hrr_files = sorted(sim_dir.glob("*_hrr.csv"))
    if not hrr_files:
        print("WARNING: No *_hrr.csv found.")
        return None

    for p in hrr_files:
        print(f"  Found HRR file: {p.name} ({p.stat().st_size:,} bytes)")
    cat_files = [p for p in hrr_files if "_cat_hrr.csv" in p.name and p.stat().st_size > 500]
    path = cat_files[0] if cat_files else max(hrr_files, key=lambda p: p.stat().st_size)
    print(f"  Using HRR file: {path.name}")

    with path.open("r", newline="") as f:
        rows = [r for r in csv.reader(f) if any(cell.strip() for cell in r)]

    if len(rows) < 3:
        print(f"WARNING: {path.name} has only {len(rows)} row(s) — skipping HRR summary.")
        return None

    try:
        float(rows[1][0])
        headers = [h.strip() for h in rows[0]]
        data_rows = rows[1:]
    except ValueError:
        headers = [h.strip() for h in rows[1]]
        data_rows = rows[2:]

    parsed = []
    for r in data_rows:
        if len(r) >= len(headers):
            try:
                parsed.append([float(v) for v in r[:len(headers)]])
            except ValueError:
                continue

    if not parsed:
        print(f"WARNING: No numeric rows parsed from {path.name} — skipping HRR summary.")
        return None

    data = np.asarray(parsed, dtype=np.float64)
    return {h: data[:, i] for i, h in enumerate(headers)}


def time_average_slice(slc, t_mask: np.ndarray):
    """Time-average a 3D Slice one SubSlice (mesh) at a time to avoid multi-GB RAM spikes."""
    sub_means = []
    min_dx = min_dy = min_dz = np.inf
    x_min = y_min = z_min = np.inf
    x_max = y_max = z_max = -np.inf

    for sub in slc.subslices:
        se = sub.extent
        # Skip 2D boundary-face fragments where the XB box touches an outer mesh face
        if (se.x_end <= se.x_start) or (se.y_end <= se.y_start) or (se.z_end <= se.z_start):
            continue

        arr = sub.data  # shape: (n_t, nx, ny, nz)
        if arr.ndim != 4:
            if hasattr(sub, "clear_cache"):
                sub.clear_cache()
            continue

        mean_3d = np.nanmean(arr[t_mask], axis=0).astype(np.float32)
        if hasattr(sub, "clear_cache"):
            sub.clear_cache()

        nx, ny, nz = mean_3d.shape
        dx_s = (se.x_end - se.x_start) / nx
        dy_s = (se.y_end - se.y_start) / ny
        dz_s = (se.z_end - se.z_start) / nz

        min_dx = min(min_dx, dx_s)
        min_dy = min(min_dy, dy_s)
        min_dz = min(min_dz, dz_s)
        x_min, x_max = min(x_min, se.x_start), max(x_max, se.x_end)
        y_min, y_max = min(y_min, se.y_start), max(y_max, se.y_end)
        z_min, z_max = min(z_min, se.z_start), max(z_max, se.z_end)
        sub_means.append((dx_s * dy_s * dz_s, se, mean_3d))

    if not sub_means:
        raise RuntimeError(f"No valid 3D subslices found for {slc.quantity.name}")

    # Stitch coarsest-to-finest so finer meshes take precedence on shared faces
    sub_means.sort(key=lambda item: item[0], reverse=True)

    Nx = int(round((x_max - x_min) / min_dx))
    Ny = int(round((y_max - y_min) / min_dy))
    Nz = int(round((z_max - z_min) / min_dz))
    grid = np.full((Nx, Ny, Nz), np.nan, dtype=np.float32)

    for _, se, mean_3d in sub_means:
        ix0 = max(0, int(round((se.x_start - x_min) / min_dx)))
        ix1 = min(Nx, int(round((se.x_end - x_min) / min_dx)))
        iy0 = max(0, int(round((se.y_start - y_min) / min_dy)))
        iy1 = min(Ny, int(round((se.y_end - y_min) / min_dy)))
        iz0 = max(0, int(round((se.z_start - z_min) / min_dz)))
        iz1 = min(Nz, int(round((se.z_end - z_min) / min_dz)))

        tx, ty, tz = ix1 - ix0, iy1 - iy0, iz1 - iz0
        sx, sy, sz = mean_3d.shape
        if (sx, sy, sz) == (tx, ty, tz):
            block = mean_3d
        else:
            ix = np.floor(np.linspace(0, sx, tx, endpoint=False)).astype(int)
            iy = np.floor(np.linspace(0, sy, ty, endpoint=False)).astype(int)
            iz = np.floor(np.linspace(0, sz, tz, endpoint=False)).astype(int)
            block = mean_3d[np.ix_(ix, iy, iz)]

        grid[ix0:ix1, iy0:iy1, iz0:iz1] = block

    if hasattr(slc, "clear_cache"):
        slc.clear_cache()

    coords = {
        "x": x_min + (np.arange(Nx) + 0.5) * min_dx,
        "y": y_min + (np.arange(Ny) + 0.5) * min_dy,
        "z": z_min + (np.arange(Nz) + 0.5) * min_dz,
    }
    return grid, coords


def main():
    # 1. Read _hrr.csv and pick quasi-steady window
    hrr = read_hrr_csv(SIM_DIR)
    t_min, t_max = T_MIN, T_MAX
    if hrr is not None:
        t_hrr = hrr["Time"]
        if t_min is None:
            t_min = 0.5 * (t_hrr[0] + t_hrr[-1])
        if t_max is None:
            t_max = t_hrr[-1]
        m = (t_hrr >= t_min) & (t_hrr <= t_max)
        q_tot = hrr["HRR"][m].mean()
        q_rad = hrr["Q_RADI"][m].mean() if "Q_RADI" in hrr else np.nan
        q_conv = hrr["Q_CONV"][m].mean() if "Q_CONV" in hrr else np.nan
        chi_r = -q_rad / q_tot if q_tot > 0 else np.nan
        print(f"=== HRR Summary ({t_min:.1f} s to {t_max:.1f} s) ===")
        print(f"  Mean HRR    : {q_tot:10.1f} kW")
        print(f"  Mean Q_RADI : {q_rad:10.1f} kW  (chi_r = {chi_r:.3f})")
        print(f"  Mean Q_CONV : {q_conv:10.1f} kW")
        print(f"  (1-chi_r)*Q : {(1.0 - chi_r) * q_tot:10.1f} kW\n")

    # 2. Load simulation metadata and filter strictly for 3D cell-centered slices
    smv_files = sorted(SIM_DIR.glob("*.smv"))
    if not smv_files:
        raise FileNotFoundError(f"No .smv file found in {SIM_DIR}")
    cat_smv = [p for p in smv_files if "_cat.smv" in p.name]
    smv_path = cat_smv[0] if cat_smv else smv_files[0]
    print(f"Loading simulation: {smv_path}")
    sim = fdsreader.Simulation(str(smv_path))

    slices_3d = {}
    for slc in sim.slices:
        ext = slc.extent
        is_3d = (
            (ext.x_end > ext.x_start)
            and (ext.y_end > ext.y_start)
            and (ext.z_end > ext.z_start)
        )
        if is_3d and slc.cell_centered and slc.quantity.name in TARGET_VARS:
            slices_3d[slc.quantity.name] = slc

    print("=== Found 3D Cell-Centered Slices ===")
    for name in TARGET_VARS:
        if name in slices_3d:
            s = slices_3d[name]
            t_info = f"[{s.times[0]:.2f}..{s.times[-1]:.2f} s]" if len(s.times) > 0 else "[EMPTY]"
            print(f"  {name:14s} | n_times={len(s.times):4d} {t_info} | extent={s.extent}")
        else:
            print(f"  {name:14s} | MISSING")

    if not slices_3d:
        raise RuntimeError(f"No 3D cell-centered slices found in {SIM_DIR}")

    sample_slc = next(iter(slices_3d.values()))
    times = np.asarray(sample_slc.times)
    if len(times) == 0:
        raise RuntimeError(f"3D slices in {SIM_DIR} have 0 frames (check git lfs pull).")

    if t_min is None:
        t_min = 0.5 * (times[0] + times[-1])
    if t_max is None:
        t_max = times[-1]
    t_mask = (times >= t_min) & (times <= t_max)
    if not np.any(t_mask):
        print("WARNING: HRR window did not overlap slice times; falling back to 2nd half of slices.")
        t_min, t_max = 0.5 * (times[0] + times[-1]), times[-1]
        t_mask = (times >= t_min) & (times <= t_max)
    print(f"\nTime-averaging {t_mask.sum()} / {len(times)} frames ({t_min:.2f}–{t_max:.2f} s)...")

    # 3. Stitch and time-average mesh-by-mesh
    means = {}
    coords = None
    for name in TARGET_VARS:
        if name not in slices_3d:
            continue
        print(f"  Processing {name}...")
        grid, c = time_average_slice(slices_3d[name], t_mask)
        if coords is None:
            coords = c
            print(
                f"  Global 3D grid shape: {grid.shape} "
                f"(dx={np.median(np.diff(coords['x'])):.3f}, "
                f"dy={np.median(np.diff(coords['y'])):.3f}, "
                f"dz={np.median(np.diff(coords['z'])):.3f} m)"
            )
        means[name] = grid
        gc.collect()

    # 4. Compute vertical profiles vs z for masking, plume tilt, and HRR verification
    x, y, z = coords["x"], coords["y"], coords["z"]
    dx = float(np.median(np.diff(x)))
    dy = float(np.median(np.diff(y)))
    dz = float(np.median(np.diff(z)))

    T_K = means["TEMPERATURE"] + 273.15
    rho = means["DENSITY"]
    u = means["U-VELOCITY"]
    w = means["W-VELOCITY"]
    hrrpuv = means["HRRPUV"]

    T_inf = float(np.nanpercentile(T_K, 5))
    rho_inf = float(np.nanpercentile(rho, 95))
    rho_ideal = rho_inf * (T_inf / T_K)
    u_amb = float(np.nanmedian(u[0, :, :]))  # upwind inflow plane

    print(
        f"\nEstimated ambient: T_inf = {T_inf:.2f} K ({T_inf - 273.15:.2f} C), "
        f"rho_inf = {rho_inf:.4f} kg/m^3, upwind U = {u_amb:.2f} m/s"
    )
    print("\n=== Vertical Plume Diagnostic (every 4th z-plane) ===")
    print(
        f"{'z [m]':>7s} | {'Q_c(z) kW':>10s} | {'Q_box kW':>10s} | {'max HRRPUV':>10s} | "
        f"{'max T [K]':>9s} | {'x_c [m]':>7s} | {'rho_err_p95':>11s}"
    )
    print("-" * 82)

    qc_z = np.zeros(len(z), dtype=np.float64)
    qc_xexit_cum = np.zeros(len(z), dtype=np.float64)

    # Cumulative convective flux leaving the downwind +x boundary from z=0 up to z_k
    xexit_flux_per_z = (
        np.nansum(rho[-1, :, :] * CP_AIR * u[-1, :, :] * (T_K[-1, :, :] - T_inf), axis=0)
        * dy * dz
    )
    qc_xexit_cum = np.cumsum(xexit_flux_per_z)

    for k in range(len(z)):
        dT_plane = T_K[:, :, k] - T_inf
        integrand = rho[:, :, k] * CP_AIR * w[:, :, k] * dT_plane
        qc_z[k] = np.nansum(integrand) * dx * dy

        if k % 4 == 0 or k == len(z) - 1:
            max_hrrpuv = np.nanmax(hrrpuv[:, :, k])
            max_T = np.nanmax(T_K[:, :, k])
            weights = np.clip(np.nan_to_num(dT_plane, nan=0.0), 0.0, None)
            w_sum = weights.sum()
            x_c = float((weights * x[:, None]).sum() / w_sum) if w_sum > 1e-6 else np.nan
            rel_err = np.abs(rho[:, :, k] - rho_ideal[:, :, k]) / np.maximum(rho[:, :, k], 1e-6)
            p95_err = 100.0 * np.nanpercentile(rel_err, 95)
            q_box = qc_z[k] + qc_xexit_cum[k]
            print(
                f"{z[k]:7.2f} | {qc_z[k]:10.1f} | {q_box:10.1f} | {max_hrrpuv:10.2f} | "
                f"{max_T:9.1f} | {x_c:7.2f} | {p95_err:10.2f}%"
            )

    # 5. Cache stitched 3D steady volume (~15-30 MB compressed) for fast PINN iteration
    np.savez_compressed(
        OUT_NPZ,
        x=x,
        y=y,
        z=z,
        t_min=t_min,
        t_max=t_max,
        T_inf=T_inf,
        rho_inf=rho_inf,
        u_amb=u_amb,
        qc_z=qc_z,
        qc_xexit_cum=qc_xexit_cum,
        **{k.replace("-", "_"): v for k, v in means.items()},
    )
    print(f"\nSaved steady 3D dataset to: {OUT_NPZ}")


if __name__ == "__main__":
    main()