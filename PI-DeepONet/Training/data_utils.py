from pathlib import Path
import h5py
import numpy as np
from scipy.ndimage import map_coordinates

T_INF = 293.15


def load_h5_case(h5_path: str | Path, time_stride: int = 2) -> dict:
    """Fast in-RAM float32 loader with time_stride=2 (~12.6 GB total for 8 cases)."""
    with h5py.File(h5_path, "r") as hf:
        data = {
            "chid": str(hf.attrs["chid"]),
            "t": hf["t"][::time_stride].astype(np.float32),
            "x": hf["x"][:].astype(np.float32),
            "y": hf["y"][:].astype(np.float32),
            "z": hf["z"][:].astype(np.float32),
            "u": hf["u"][::time_stride].astype(np.float32),
            "v": hf["v"][::time_stride].astype(np.float32),
            "w": hf["w"][::time_stride].astype(np.float32),
            "T": hf["T"][::time_stride].astype(np.float32),
            "pde_mask": hf["pde_mask"][::time_stride].astype(bool),
            "hrr_kw": hf["hrr_kw_aligned"][::time_stride].astype(np.float32),
            "max_flame_z": float(hf.attrs.get("max_flame_z_m", 0.6)),
            "rad_frac": float(hf.attrs.get("effective_radiative_fraction", 0.18)),
        }
    return data


def _interp_4d(arr: np.ndarray, idx_coords: np.ndarray) -> np.ndarray:
    return map_coordinates(arr, idx_coords, order=1, mode="nearest").astype(np.float32)


def _all_corners_valid(mask_bool: np.ndarray, idx_coords: np.ndarray) -> bool:
    """True iff all 16 surrounding 4D grid vertices of every trajectory point are flame-free."""
    shape = mask_bool.shape
    lo = [np.clip(np.floor(idx_coords[d]).astype(np.int32), 0, shape[d] - 1) for d in range(4)]
    hi = [np.clip(lo[d] + 1, 0, shape[d] - 1) for d in range(4)]
    for dt in (lo[0], hi[0]):
        for dx in (lo[1], hi[1]):
            for dy in (lo[2], hi[2]):
                for dz in (lo[3], hi[3]):
                    if not np.all(mask_bool[dt, dx, dy, dz]):
                        return False
    return True


def sample_drone_trajectory(
    h5_data: dict,
    rng: np.random.Generator,
    duration: float = 2.5,
    n_points: int = 64,
    margin_m: float = 0.08,
    add_sensor_noise: bool = False,
    max_attempts: int = 100,
    t_start_fixed: float | None = None,
    z_band: tuple[float, float] | None = None,
) -> dict:
    """Sample a flame-free 3D drone flight window in local time tau in [0, duration]."""
    t_grid, x_grid, y_grid, z_grid = h5_data["t"], h5_data["x"], h5_data["y"], h5_data["z"]
    t_min, t_max = float(t_grid[0]), float(t_grid[-1])

    x_lo, x_hi = float(x_grid[0]) + margin_m, float(x_grid[-1]) - margin_m
    y_lo, y_hi = float(y_grid[0]) + margin_m, float(y_grid[-1]) - margin_m
    z_lo_abs = max(float(z_grid[0]) + margin_m, 0.25)
    z_hi_abs = float(z_grid[-1]) - margin_m
    z_safe = min(h5_data["max_flame_z"] + 0.15, z_hi_abs - 0.30)

    tau = np.linspace(0.0, duration, n_points, dtype=np.float32)
    s = tau / duration

    traj_choices = ["bowtie_cross", "orbit_cross", "transect", "helix", "figure8"]
    traj_probs = [0.35, 0.25, 0.15, 0.15, 0.10]

    for _ in range(max_attempts):
        t_start = (
            float(t_start_fixed)
            if t_start_fixed is not None
            else float(rng.uniform(t_min, t_max - duration))
        )
        t_traj = t_start + tau
        traj_type = str(rng.choice(traj_choices, p=traj_probs))

        if z_band is not None:
            zb_lo = max(z_safe, min(z_band[0], z_hi_abs - 0.15))
            zb_hi = max(zb_lo + 0.10, min(z_band[1], z_hi_abs))
        else:
            zb_lo = max(z_safe, min(1.9, z_hi_abs - 0.45)) if rng.random() < 0.5 else z_safe
            zb_hi = z_hi_abs

        xc = 0.5 * (x_lo + x_hi) + rng.uniform(-0.22, 0.22)
        yc = 0.5 * (y_lo + y_hi) + rng.uniform(-0.22, 0.22)
        max_rx = 0.45 * (x_hi - x_lo)
        max_ry = 0.45 * (y_hi - y_lo)

        if traj_type == "bowtie_cross":
            half_span = rng.uniform(0.35, min(0.75, max_rx, max_ry))
            angle = rng.uniform(0.0, 2.0 * np.pi)
            u_loc = np.empty(n_points, dtype=np.float32)
            v_loc = np.empty(n_points, dtype=np.float32)

            m1 = s < 0.40
            m2 = (s >= 0.40) & (s < 0.60)
            m3 = s >= 0.60

            p1 = s[m1] / 0.40
            u_loc[m1] = -half_span + 2.0 * half_span * p1
            v_loc[m1] = 0.0

            p2 = (s[m2] - 0.40) / 0.20
            u_loc[m2] = half_span * np.cos(0.5 * np.pi * p2)
            v_loc[m2] = -half_span * np.sin(0.5 * np.pi * p2)

            p3 = (s[m3] - 0.60) / 0.40
            u_loc[m3] = 0.0
            v_loc[m3] = -half_span + 2.0 * half_span * p3

            x_traj = xc + u_loc * np.cos(angle) - v_loc * np.sin(angle)
            y_traj = yc + u_loc * np.sin(angle) + v_loc * np.cos(angle)

            dz = rng.uniform(0.15, 0.55) * rng.choice([-1.0, 1.0])
            z0 = rng.uniform(zb_lo, zb_hi)
            z1 = np.clip(z0 + dz, zb_lo, zb_hi)
            z_traj = z0 + (z1 - z0) * s

        elif traj_type == "orbit_cross":
            radius = rng.uniform(0.28, min(0.75, max_rx, max_ry))
            theta0 = rng.uniform(0.0, 2.0 * np.pi)
            arc_rad = rng.uniform(np.pi, 1.5 * np.pi) * rng.choice([-1.0, 1.0])
            theta1 = theta0 + arc_rad

            x_traj = np.empty(n_points, dtype=np.float32)
            y_traj = np.empty(n_points, dtype=np.float32)
            split = 0.62
            m_arc = s <= split
            m_cut = ~m_arc

            th = theta0 + arc_rad * (s[m_arc] / split)
            x_traj[m_arc] = xc + radius * np.cos(th)
            y_traj[m_arc] = yc + radius * np.sin(th)

            p_cut = (s[m_cut] - split) / (1.0 - split)
            x_end, y_end = radius * np.cos(theta1), radius * np.sin(theta1)
            x_traj[m_cut] = xc + x_end * (1.0 - 2.0 * p_cut)
            y_traj[m_cut] = yc + y_end * (1.0 - 2.0 * p_cut)

            dz = rng.uniform(0.15, 0.55) * rng.choice([-1.0, 1.0])
            z0 = rng.uniform(zb_lo, zb_hi)
            z1 = np.clip(z0 + dz, zb_lo, zb_hi)
            z_traj = z0 + (z1 - z0) * s

        elif traj_type == "helix":
            radius = rng.uniform(0.20, min(0.72, max_rx, max_ry))
            theta0 = rng.uniform(0.0, 2.0 * np.pi)
            turns = rng.uniform(0.6, 1.3) * rng.choice([-1.0, 1.0])
            theta = theta0 + 2.0 * np.pi * turns * s
            x_traj = xc + radius * np.cos(theta)
            y_traj = yc + radius * np.sin(theta)
            z0 = rng.uniform(zb_lo, zb_hi)
            z1 = np.clip(z0 + rng.uniform(-0.5, 0.5), zb_lo, zb_hi)
            z_traj = z0 + (z1 - z0) * s

        elif traj_type == "transect":
            angle = rng.uniform(0.0, 2.0 * np.pi)
            span = rng.uniform(0.8, min(1.6, x_hi - x_lo, y_hi - y_lo))
            dx_h, dy_h = 0.5 * span * np.cos(angle), 0.5 * span * np.sin(angle)
            curve = rng.uniform(-0.2, 0.2) * np.sin(np.pi * s)
            x_traj = xc + np.linspace(-dx_h, dx_h, n_points) - curve * np.sin(angle)
            y_traj = yc + np.linspace(-dy_h, dy_h, n_points) + curve * np.cos(angle)
            z0 = rng.uniform(zb_lo, zb_hi)
            z1 = np.clip(z0 + rng.uniform(-0.4, 0.4), zb_lo, zb_hi)
            z_traj = z0 + (z1 - z0) * s

        else:  # figure8
            ax = rng.uniform(0.30, min(0.72, max_rx))
            ay = rng.uniform(0.30, min(0.72, max_ry))
            phi = rng.uniform(0.0, 2.0 * np.pi)
            rot = rng.uniform(0.0, np.pi)
            u_loc = ax * np.sin(2.0 * np.pi * s + phi)
            v_loc = ay * np.sin(4.0 * np.pi * s + phi)
            x_traj = xc + u_loc * np.cos(rot) - v_loc * np.sin(rot)
            y_traj = yc + u_loc * np.sin(rot) + v_loc * np.cos(rot)
            z0 = rng.uniform(zb_lo, zb_hi)
            z_traj = np.clip(z0 + rng.uniform(-0.25, 0.25) * np.sin(2.0 * np.pi * s), zb_lo, zb_hi)

        if (
            np.any(x_traj < x_lo) or np.any(x_traj > x_hi)
            or np.any(y_traj < y_lo) or np.any(y_traj > y_hi)
            or np.any(z_traj < z_lo_abs) or np.any(z_traj > z_hi_abs)
        ):
            continue

        it = (t_traj - t_grid[0]) / (t_grid[-1] - t_grid[0]) * (len(t_grid) - 1)
        ix = (x_traj - x_grid[0]) / (x_grid[-1] - x_grid[0]) * (len(x_grid) - 1)
        iy = (y_traj - y_grid[0]) / (y_grid[-1] - y_grid[0]) * (len(y_grid) - 1)
        iz = (z_traj - z_grid[0]) / (z_grid[-1] - z_grid[0]) * (len(z_grid) - 1)
        idx_coords = np.vstack([it, ix, iy, iz])

        if _all_corners_valid(h5_data["pde_mask"], idx_coords):
            it_lo = max(0, int(np.floor(it.min())))
            it_hi = min(len(t_grid) - 1, int(np.ceil(it.max())))

            idx_local = idx_coords.copy()
            idx_local[0] -= it_lo

            u_obs = _interp_4d(h5_data["u"][it_lo : it_hi + 1], idx_local)
            v_obs = _interp_4d(h5_data["v"][it_lo : it_hi + 1], idx_local)
            w_obs = _interp_4d(h5_data["w"][it_lo : it_hi + 1], idx_local)
            T_obs = _interp_4d(h5_data["T"][it_lo : it_hi + 1], idx_local)

            # Skip blind flights that miss the plume completely
            if float(T_obs.max()) < (T_INF + 5.0) and float(w_obs.max()) < 0.35:
                continue

            if add_sensor_noise:
                u_obs += rng.normal(0.0, 0.04, size=n_points).astype(np.float32)
                v_obs += rng.normal(0.0, 0.04, size=n_points).astype(np.float32)
                w_obs += rng.normal(0.0, 0.04, size=n_points).astype(np.float32)
                T_obs += rng.normal(0.0, 0.4, size=n_points).astype(np.float32)

            branch_input = np.stack(
                [x_traj, y_traj, z_traj, tau, u_obs, v_obs, w_obs, T_obs], axis=-1
            ).astype(np.float32)

            win_idx = (t_grid >= t_start) & (t_grid <= t_start + duration)
            q_target = float(np.mean(h5_data["hrr_kw"][win_idx]))
            qc_target = (1.0 - h5_data["rad_frac"]) * q_target

            return {
                "branch_input": branch_input,
                "t_start": t_start,
                "duration": duration,
                "q_target_kw": q_target,
                "qc_target_kw": qc_target,
                "traj_type": traj_type,
            }

    raise RuntimeError(f"[{h5_data['chid']}] Failed to find flame-free flight after {max_attempts} tries.")


def sample_multi_drone_flights(
    h5_data: dict,
    rng: np.random.Generator,
    n_drones: int = 2,
    duration: float = 2.5,
    n_points: int = 64,
    add_sensor_noise: bool = False,
) -> dict:
    """
    Sample `n_drones` simultaneous flame-free flights over the same [t_start, t_start+duration]
    window at staggered altitudes so the branch sees both vertical decay and horizontal width.
    """
    z_hi = float(h5_data["z"][-1]) - 0.08
    z_safe = min(h5_data["max_flame_z"] + 0.15, z_hi - 0.30)

    for _ in range(8):
        # 50% of the time start from a shared upper band to prevent altitude-to-Q leakage
        z_floor = max(z_safe, min(1.85, z_hi - 0.55)) if rng.random() < 0.5 else z_safe
        edges = np.linspace(z_floor, z_hi, n_drones + 1)

        try:
            first = sample_drone_trajectory(
                h5_data,
                rng,
                duration=duration,
                n_points=n_points,
                add_sensor_noise=add_sensor_noise,
                z_band=(float(edges[0]), float(edges[1])),
            )
            drones = [first["branch_input"]]
            for k in range(1, n_drones):
                nxt = sample_drone_trajectory(
                    h5_data,
                    rng,
                    duration=duration,
                    n_points=n_points,
                    add_sensor_noise=add_sensor_noise,
                    t_start_fixed=first["t_start"],
                    z_band=(float(edges[k]), float(edges[k + 1])),
                )
                drones.append(nxt["branch_input"])

            return {
                "branch_input": np.stack(drones, axis=0),  # (n_drones, n_points, 8)
                "t_start": first["t_start"],
                "duration": duration,
                "q_target_kw": first["q_target_kw"],
                "qc_target_kw": first["qc_target_kw"],
            }
        except RuntimeError:
            continue

    raise RuntimeError(f"[{h5_data['chid']}] Failed to sample {n_drones}-drone swarm.")


def build_flux_plane(
    case: dict,
    tau_eval: float,
    n_grid: int = 20,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """
    Build a horizontal control-volume plane above max_flame_z for convective enthalpy flux Q_c.
    Sampling z_plane randomly across the plume height enforces Q_c(z) = const at every elevation.
    """
    z_hi = float(case["z"][-1]) - 0.15
    z_lo = min(max(case["max_flame_z"] + 0.25, 1.0), z_hi - 0.10)
    z_plane = float(rng.uniform(z_lo, z_hi)) if rng is not None else 0.5 * (z_lo + z_hi)

    xs = np.linspace(float(case["x"][1]), float(case["x"][-2]), n_grid, dtype=np.float32)
    ys = np.linspace(float(case["y"][1]), float(case["y"][-2]), n_grid, dtype=np.float32)
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.stack([
        gx.ravel(),
        gy.ravel(),
        np.full(gx.size, z_plane, dtype=np.float32),
        np.full(gx.size, tau_eval, dtype=np.float32),
    ], axis=-1)
    return coords, dx * dy


def sample_batch(
    cases: list[dict],
    rng: np.random.Generator,
    batch_size: int = 8,
    n_drones: int = 2,
    n_drone_pts: int = 64,
    n_sup: int = 512,
    n_colloc: int = 256,
    flux_grid: int = 20,
    duration: float = 2.5,
    add_sensor_noise: bool = True,
) -> dict:
    """Generate one batch of multi-drone flights + 3-tier stratified 3D targets + PDE points."""
    branch_list, sup_c_list, sup_y_list, colloc_list = [], [], [], []
    flux_c_list, flux_da_list, q_list, qc_list, rad_list = [], [], [], [], []

    for _ in range(batch_size):
        case = cases[int(rng.integers(0, len(cases)))]
        flight = sample_multi_drone_flights(
            case,
            rng,
            n_drones=n_drones,
            duration=duration,
            n_points=n_drone_pts,
            add_sensor_noise=add_sensor_noise,
        )
        t0 = flight["t_start"]
        t_idx_all = np.where((case["t"] >= t0) & (case["t"] <= t0 + duration))[0]
        recent_cut = max(1, int(0.75 * len(t_idx_all)))
        t_idx_recent = t_idx_all[recent_cut:]

        # Oversample candidates so the narrow hot plume core right above the flame is well populated
        n_cand = n_sup * 12
        it_s = np.concatenate([
            rng.choice(t_idx_recent, size=n_cand // 2),
            rng.choice(t_idx_all, size=n_cand - n_cand // 2),
        ])
        ix_s = rng.integers(0, len(case["x"]), size=n_cand)
        iy_s = rng.integers(0, len(case["y"]), size=n_cand)
        iz_s = rng.integers(0, len(case["z"]), size=n_cand)

        valid = case["pde_mask"][it_s, ix_s, iy_s, iz_s]
        it_s, ix_s, iy_s, iz_s = it_s[valid], ix_s[valid], iy_s[valid], iz_s[valid]

        # 3-tier stratification: 35% hot core, 35% warm shear layer, 30% ambient air
        T_cand = case["T"][it_s, ix_s, iy_s, iz_s]
        w_cand = case["w"][it_s, ix_s, iy_s, iz_s]
        hot_mask = (T_cand > (T_INF + 25.0)) | (w_cand > 1.2)
        warm_mask = (T_cand > (T_INF + 3.0)) & (~hot_mask)
        cool_mask = ~(hot_mask | warm_mask)

        hot_idx = np.where(hot_mask)[0]
        warm_idx = np.where(warm_mask)[0]
        cool_idx = np.where(cool_mask)[0]

        n_hot = min(len(hot_idx), int(0.35 * n_sup))
        n_warm = min(len(warm_idx), int(0.35 * n_sup))
        n_cool = n_sup - n_hot - n_warm

        parts = []
        if n_hot > 0:
            parts.append(rng.choice(hot_idx, size=n_hot, replace=False))
        if n_warm > 0:
            parts.append(rng.choice(warm_idx, size=n_warm, replace=False))
        if len(cool_idx) > 0:
            parts.append(rng.choice(cool_idx, size=n_cool, replace=len(cool_idx) < n_cool))
        else:
            parts.append(rng.choice(np.arange(len(T_cand)), size=n_cool, replace=True))

        chosen = np.concatenate(parts)
        it_s, ix_s, iy_s, iz_s = it_s[chosen], ix_s[chosen], iy_s[chosen], iz_s[chosen]

        sup_coords = np.stack([
            case["x"][ix_s], case["y"][iy_s], case["z"][iz_s], case["t"][it_s] - t0
        ], axis=-1).astype(np.float32)

        sup_targets = np.stack([
            case["u"][it_s, ix_s, iy_s, iz_s],
            case["v"][it_s, ix_s, iy_s, iz_s],
            case["w"][it_s, ix_s, iy_s, iz_s],
            case["T"][it_s, ix_s, iy_s, iz_s],
        ], axis=-1).astype(np.float32)

        # Continuous collocation points strictly outside the dilated flame buffer
        colloc_chunks = []
        collected = 0
        while collected < n_colloc:
            m = n_colloc * 2
            cand = np.column_stack([
                rng.uniform(case["x"][1], case["x"][-2], size=m),
                rng.uniform(case["y"][1], case["y"][-2], size=m),
                rng.uniform(max(0.15, float(case["z"][1])), case["z"][-2], size=m),
                rng.uniform(0.0, duration, size=m),
            ]).astype(np.float32)
            it_c = np.clip(np.searchsorted(case["t"], cand[:, 3] + t0), 0, len(case["t"]) - 1)
            ix_c = np.clip(np.searchsorted(case["x"], cand[:, 0]), 0, len(case["x"]) - 1)
            iy_c = np.clip(np.searchsorted(case["y"], cand[:, 1]), 0, len(case["y"]) - 1)
            iz_c = np.clip(np.searchsorted(case["z"], cand[:, 2]), 0, len(case["z"]) - 1)
            ok = case["pde_mask"][it_c, ix_c, iy_c, iz_c]
            good = cand[ok]
            colloc_chunks.append(good)
            collected += len(good)
        colloc_pts = np.concatenate(colloc_chunks, axis=0)[:n_colloc]

        flux_coords, flux_da = build_flux_plane(case, tau_eval=duration, n_grid=flux_grid, rng=rng)

        branch_list.append(flight["branch_input"])
        sup_c_list.append(sup_coords)
        sup_y_list.append(sup_targets)
        colloc_list.append(colloc_pts)
        flux_c_list.append(flux_coords)
        flux_da_list.append(flux_da)
        q_list.append(flight["q_target_kw"])
        qc_list.append(flight["qc_target_kw"])
        rad_list.append(case["rad_frac"])

    return {
        "branch_input": np.stack(branch_list),
        "sup_coords": np.stack(sup_c_list),
        "sup_targets": np.stack(sup_y_list),
        "colloc_coords": np.stack(colloc_list),
        "flux_coords": np.stack(flux_c_list),
        "flux_dA": np.array(flux_da_list, dtype=np.float32),
        "q_target": np.array(q_list, dtype=np.float32),
        "qc_target": np.array(qc_list, dtype=np.float32),
        "rad_frac": np.array(rad_list, dtype=np.float32),
    }


def build_fixed_validation_batches(
    val_cases: list[dict],
    n_batches: int = 6,
    batch_size: int = 8,
    n_drones: int = 2,
    seed: int = 999,
) -> list[dict]:
    """Pre-generate deterministic validation flights so val metrics are noise-free."""
    rng = np.random.default_rng(seed)
    return [
        sample_batch(val_cases, rng, batch_size=batch_size, n_drones=n_drones, add_sensor_noise=False)
        for _ in range(n_batches)
    ]