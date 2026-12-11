import gc
from pathlib import Path

import fdsreader
import h5py
import numpy as np
from scipy.ndimage import binary_dilation

# ==================== CONFIGURATION ====================
# Works whether saved in CFD_Project/McCaffrey_22/Scripts/ or CFD_Project/
_HERE = Path(__file__).resolve()
PROJECT_ROOT = next(
    (p for p in _HERE.parents if (p / "McCaffrey_22").is_dir()),
    _HERE.parents[2],
)

INPUT_DIRS = [
    PROJECT_ROOT / "McCaffrey_22" / "Simulation Data",
    PROJECT_ROOT / "McCaffrey_45_kW_11" / "Simulation Data",
]
# Matches the default h5_dataset/ path expected by plot_drone_flights.py
OUTPUT_DIR = PROJECT_ROOT / "McCaffrey_22" / "h5_dataset"

T_SPINUP = 10.0  # Drop initial transient (s)
FLAME_THRESH_KW_M3 = 1.0  # HRRPUV threshold defining reacting cells (kW/m^3)
FLAME_DILATE_CELLS = 2  # 3D buffer around flame sheet for clean PDE derivatives
T_INF_K = 293.15  # Ambient temperature for convective flux sanity check
CP_AIR = 1005.0  # J/(kg*K) approximate air Cp for sanity check
OVERWRITE = False

QUANTITIES = {
    "TEMPERATURE": "T",
    "DENSITY": "rho",
    "PRESSURE": "p",
    "U-VELOCITY": "u",
    "V-VELOCITY": "v",
    "W-VELOCITY": "w",
    "HRRPUV": "hrrpuv",
}
OPTIONAL_QUANTITIES = {"PRESSURE"}
# =======================================================


def is_completed_fds_case(case_dir: Path) -> bool:
  smv_files = list(case_dir.glob("*.smv"))
  out_files = list(case_dir.glob("*.out"))
  if not smv_files or not out_files:
    return False
  return "STOP: FDS completed successfully" in out_files[0].read_text(
      errors="ignore"
  )


def get_case_name(case_dir: Path) -> str:
  """Use the FDS .smv stem (CHID) so both cases don't get named 'Simulation Data.h5'."""
  smv_files = sorted(case_dir.glob("*.smv"))
  if smv_files:
    return smv_files[0].stem
  if case_dir.name.lower() == "simulation data":
    return case_dir.parent.name
  return case_dir.name


def build_dilated_flame_mask(
    hrrpuv_w_m3: np.ndarray, thresh_kw_m3: float, radius: int
) -> np.ndarray:
  """Returns bool array (Nt, Nx, Ny, Nz): True inside or within `radius` cells of reacting zone."""
  reacting = hrrpuv_w_m3 > (thresh_kw_m3 * 1000.0)
  if radius <= 0:
    return reacting

  struct_3d = np.ones((2 * radius + 1,) * 3, dtype=bool)
  buffered = np.empty_like(reacting, dtype=bool)
  for it in range(reacting.shape[0]):
    if reacting[it].any():
      buffered[it] = binary_dilation(reacting[it], structure=struct_3d)
    else:
      buffered[it] = False
  return buffered


def convert_case_to_h5(case_dir: Path, out_path: Path) -> None:
  tmp_path = out_path.with_suffix(".tmp.h5")
  if tmp_path.exists():
    tmp_path.unlink()

  sim = fdsreader.Simulation(str(case_dir))
  chid = sim.chid

  ref_t = None
  ref_coords = None
  fluid_mask = None
  saved_keys = []

  with h5py.File(tmp_path, "w") as hf:
    # 1. Store raw HRR curves
    hrr_t = np.asarray(sim.hrr["Time"], dtype=np.float32)
    hrr_q = np.asarray(sim.hrr["HRR"], dtype=np.float32)
    hf.create_dataset("hrr_time", data=hrr_t)
    hf.create_dataset("hrr_kw", data=hrr_q)

    has_q_radi = "Q_RADI" in sim.hrr
    q_radi = (
        np.asarray(sim.hrr["Q_RADI"], dtype=np.float32) if has_q_radi else None
    )
    if has_q_radi:
      hf.create_dataset("q_radi_kw", data=q_radi)

    # 2. Extract and validate each 3D cell-centered slice
    for fds_name, key in QUANTITIES.items():
      candidates = [
          s
          for s in sim.slices.filter_by_quantity(fds_name)
          if s.type == "3D" and s.cell_centered
      ]
      if len(candidates) == 0 and fds_name in OPTIONAL_QUANTITIES:
        print(
            f"[WARN] [{chid}] Missing optional quantity {fds_name}; continuing"
            f" without '{key}'",
            flush=True,
        )
        continue
      if len(candidates) != 1:
        raise RuntimeError(
            f"[{chid}] Expected 1 3D cell-centered slice for {fds_name}, found"
            f" {len(candidates)}"
        )
      slc = candidates[0]

      data, coords = slc.to_global(
          masked=True, fill=np.nan, return_coordinates=True
      )
      times = np.asarray(slc.times, dtype=np.float32)
      t_mask = times >= (T_SPINUP - 1e-6)
      if not np.any(t_mask):
        raise RuntimeError(
            f"[{chid}] No slice frames found with t >= {T_SPINUP}s"
        )

      t_sub = times[t_mask]
      arr = data[t_mask].astype(np.float32, copy=False)  # (Nt, Nx, Ny, Nz)
      coords_f32 = {
          ax: np.asarray(coords[ax], dtype=np.float32) for ax in ("x", "y", "z")
      }

      # Free fdsreader cache immediately
      del data
      if hasattr(slc, "clear_cache"):
        slc.clear_cache()

      # Verify shape and coordinate consistency across all quantities
      expected_spatial = (
          len(coords_f32["x"]),
          len(coords_f32["y"]),
          len(coords_f32["z"]),
      )
      if arr.shape[1:] != expected_spatial:
        raise RuntimeError(
            f"[{chid}] {key} shape {arr.shape[1:]} != coords {expected_spatial}"
        )

      if ref_t is None:
        ref_t = t_sub
        ref_coords = coords_f32
        hf.create_dataset("t", data=ref_t)
        for ax, vec in ref_coords.items():
          hf.create_dataset(ax, data=vec)
      else:
        if len(t_sub) != len(ref_t) or not np.allclose(t_sub, ref_t, atol=1e-4):
          raise RuntimeError(f"[{chid}] Time grid mismatch on {key}")
        for ax in ("x", "y", "z"):
          if len(coords_f32[ax]) != len(ref_coords[ax]) or not np.allclose(
              coords_f32[ax], ref_coords[ax], atol=1e-5
          ):
            raise RuntimeError(f"[{chid}] Coordinate '{ax}' mismatch on {key}")

      # Intersect valid (non-NaN) fluid mask across all quantities
      valid_this = ~np.any(np.isnan(arr), axis=0)
      fluid_mask = (
          valid_this if fluid_mask is None else (fluid_mask & valid_this)
      )

      # Unit conversion to SI
      if key == "T":
        arr = arr + 273.15  # °C -> K
      elif key == "hrrpuv":
        arr = arr * 1000.0  # kW/m^3 -> W/m^3

      arr_clean = np.nan_to_num(arr, nan=0.0)

      # Build combustion masks when processing HRRPUV
      if key == "hrrpuv":
        flame_mask = build_dilated_flame_mask(
            arr_clean, FLAME_THRESH_KW_M3, FLAME_DILATE_CELLS
        )
        hf.create_dataset(
            "flame_mask",
            data=flame_mask,
            chunks=(1, *flame_mask.shape[1:]),
            compression="lzf",
        )
        raw_reacting = arr_clean > (FLAME_THRESH_KW_M3 * 1000.0)
        if raw_reacting.any():
          z_hits = np.where(raw_reacting.any(axis=(0, 1, 2)))[0]
          max_flame_z = float(ref_coords["z"][z_hits[-1]])
        else:
          max_flame_z = 0.0
        hf.attrs["max_flame_z_m"] = max_flame_z
        del flame_mask, raw_reacting

      hf.create_dataset(
          key,
          data=arr_clean,
          chunks=(1, *arr_clean.shape[1:]),
          compression="lzf",
      )
      saved_keys.append(key)
      del arr, arr_clean
      gc.collect()

    # 3. Save final fluid mask and non-reacting PDE mask
    hf.create_dataset("fluid_mask", data=fluid_mask, compression="lzf")
    pde_mask = fluid_mask[None, :, :, :] & (~hf["flame_mask"][:])
    hf.create_dataset(
        "pde_mask",
        data=pde_mask,
        chunks=(1, *pde_mask.shape[1:]),
        compression="lzf",
    )
    del pde_mask

    # 4. Interpolate HRR onto exact slice timestamps
    hrr_aligned = np.interp(ref_t, hrr_t, hrr_q).astype(np.float32)
    hf.create_dataset("hrr_kw_aligned", data=hrr_aligned)
    mean_hrr = float(hrr_aligned.mean())

    if has_q_radi:
      q_radi_aligned = np.interp(ref_t, hrr_t, q_radi).astype(np.float32)
      hf.create_dataset("q_radi_kw_aligned", data=q_radi_aligned)
      rad_frac = float(-q_radi_aligned.mean() / max(mean_hrr, 1e-6))
      hf.attrs["effective_radiative_fraction"] = rad_frac

    # 5. Store grid metadata & units
    dx = float(np.mean(np.diff(ref_coords["x"])))
    dy = float(np.mean(np.diff(ref_coords["y"])))
    dz = float(np.mean(np.diff(ref_coords["z"])))
    dt = float(np.mean(np.diff(ref_t)))

    hf.attrs["chid"] = chid
    hf.attrs["t_spinup_s"] = T_SPINUP
    hf.attrs["mean_hrr_kw"] = mean_hrr
    hf.attrs["q_target_kw"] = mean_hrr
    hf.attrs["flame_thresh_kw_m3"] = FLAME_THRESH_KW_M3
    hf.attrs["flame_dilate_cells"] = FLAME_DILATE_CELLS
    hf.attrs["dx_m"] = dx
    hf.attrs["dy_m"] = dy
    hf.attrs["dz_m"] = dz
    hf.attrs["dt_s"] = dt
    hf.attrs["has_pressure"] = "p" in saved_keys
    hf.attrs["saved_quantities"] = ",".join(saved_keys)
    hf.attrs["units"] = "T:K, rho:kg/m3, p:Pa, uvw:m/s, hrrpuv:W/m3, hrr:kW"

    # 6. Read-back physics sanity check: convective enthalpy flux above flame
    z_check = min(
        max(hf.attrs["max_flame_z_m"] + 0.5, 1.8),
        float(ref_coords["z"][-1]) - 0.1,
    )
    iz = int(np.argmin(np.abs(ref_coords["z"] - z_check)))
    rho_plane = hf["rho"][:, :, :, iz]
    T_plane = hf["T"][:, :, :, iz]
    w_plane = hf["w"][:, :, :, iz]
    mask_plane = fluid_mask[:, :, iz][None, :, :]
    q_conv_t = (
        np.sum(
            rho_plane * CP_AIR * (T_plane - T_INF_K) * w_plane * mask_plane,
            axis=(1, 2),
        )
        * dx
        * dy
        / 1000.0
    )
    mean_q_conv = float(q_conv_t.mean())
    hf.attrs["sanity_z_m"] = float(ref_coords["z"][iz])
    hf.attrs["sanity_mean_q_conv_kw"] = mean_q_conv

  if hasattr(sim, "clear_cache"):
    sim.clear_cache()
  del sim
  gc.collect()

  # Atomic rename only after full write + read-back succeeded
  tmp_path.replace(out_path)

  print(
      f"[OK] {chid:24s} | shape={tuple(ref_t.shape) + fluid_mask.shape} "
      f"| mean Q={mean_hrr:5.1f} kW |"
      f" Q_c(@z={ref_coords['z'][iz]:.2f}m)={mean_q_conv:5.1f} kW "
      f"({mean_q_conv / max(mean_hrr, 1e-6):.2f}) |"
      f" max_flame_z={hf_attr_z(out_path):.2f} m",
      flush=True,
  )


def hf_attr_z(path: Path) -> float:
  with h5py.File(path, "r") as hf:
    return float(hf.attrs["max_flame_z_m"])


def find_case_dirs(roots: list[Path]) -> list[Path]:
  found: set[Path] = set()
  for root in roots:
    print(f"[SCAN] {root} (exists={root.exists()})", flush=True)
    if not root.exists():
      continue
    for smv in root.rglob("*.smv"):
      found.add(smv.parent)
  return sorted(found)


def main() -> None:
  OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
  case_dirs = find_case_dirs(INPUT_DIRS)

  if not case_dirs:
    print(
        "No case directories with .smv files found. Check INPUT_DIRS.",
        flush=True,
    )
    return

  for case_dir in case_dirs:
    case_name = get_case_name(case_dir)
    if not is_completed_fds_case(case_dir):
      print(f"[SKIP] {case_dir} (incomplete or missing .smv/.out)", flush=True)
      continue
    out_path = OUTPUT_DIR / f"{case_name}.h5"
    if out_path.exists() and not OVERWRITE:
      print(f"[SKIP] {out_path.name} (already exists)", flush=True)
      continue
    print(f"[START] {case_name}...", flush=True)
    try:
      convert_case_to_h5(case_dir, out_path)
    except Exception as exc:
      print(f"[FAIL] {case_name}: {exc}", flush=True)


if __name__ == "__main__":
  main()