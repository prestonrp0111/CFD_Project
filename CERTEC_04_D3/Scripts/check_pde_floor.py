import sys
from pathlib import Path
import numpy as np

NPZ_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("CERTEC_04_D3/steady_plume_3d.npz")
G = 9.81
CP_J = 1005.0   # J/(kg*K)
PR_T = 0.5      # FDS default turbulent Prandtl number


def grad3(f, dx, dy, dz):
    return (
        np.gradient(f, dx, axis=0),
        np.gradient(f, dy, axis=1),
        np.gradient(f, dz, axis=2),
    )


def div_stress(u, v, w, mu, dx, dy, dz):
    """Compute div[mu * (grad(u) + grad(u)^T - 2/3 div(u) I)] for each component."""
    ux, uy, uz = grad3(u, dx, dy, dz)
    vx, vy, vz = grad3(v, dx, dy, dz)
    wx, wy, wz = grad3(w, dx, dy, dz)
    div_u = ux + vy + wz

    txx = mu * (2.0 * ux - (2.0 / 3.0) * div_u)
    tyy = mu * (2.0 * vy - (2.0 / 3.0) * div_u)
    tzz = mu * (2.0 * wz - (2.0 / 3.0) * div_u)
    txy = mu * (uy + vx)
    txz = mu * (uz + wx)
    tyz = mu * (vz + wy)

    fx = np.gradient(txx, dx, axis=0) + np.gradient(txy, dy, axis=1) + np.gradient(txz, dz, axis=2)
    fy = np.gradient(txy, dx, axis=0) + np.gradient(tyy, dy, axis=1) + np.gradient(tyz, dz, axis=2)
    fz = np.gradient(txz, dx, axis=0) + np.gradient(tyz, dy, axis=1) + np.gradient(tzz, dz, axis=2)
    return fx, fy, fz


def rel_rms(res, scale, mask):
    r = np.sqrt(np.nanmean(res[mask] ** 2))
    s = np.sqrt(np.nanmean(scale[mask] ** 2))
    return r, s, 100.0 * r / max(s, 1e-12)


def main():
    d = np.load(NPZ_PATH)
    x, y, z = d["x"], d["y"], d["z"]
    dx, dy, dz = float(np.median(np.diff(x))), float(np.median(np.diff(y))), float(np.median(np.diff(z)))
    T_inf = float(d["T_inf"])
    rho_inf = float(d["rho_inf"])

    u = d["U_VELOCITY"].astype(np.float64)
    v = d["V_VELOCITY"].astype(np.float64)
    w = d["W_VELOCITY"].astype(np.float64)
    T = d["TEMPERATURE"].astype(np.float64) + 273.15
    rho = d["DENSITY"].astype(np.float64)
    p = d["PRESSURE"].astype(np.float64)
    hrrpuv = d["HRRPUV"].astype(np.float64)
    mu = d["VISCOSITY"].astype(np.float64)

    # 1. Cumulative integrated HRR vs height
    hrr_per_z = np.nansum(hrrpuv, axis=(0, 1)) * dx * dy * dz  # kW per z-slab
    total_hrr_vol = float(np.nansum(hrr_per_z))
    cum_hrr = np.cumsum(hrr_per_z)

    print(f"=== Volume-Integrated HRRPUV: {total_hrr_vol:.1f} kW ===")
    print(f"{'z_cut [m]':>9s} | {'% HRR below':>11s} | {'HRR above [kW]':>14s} | {'Slab height [m]':>15s}")
    print("-" * 58)
    for zc in [5.0, 6.0, 7.0, 7.5, 8.0, 8.5, 9.0, 10.0]:
        k = int(np.searchsorted(z, zc))
        below = cum_hrr[k - 1] if k > 0 else 0.0
        above = total_hrr_vol - below
        print(f"{zc:9.2f} | {100.0 * below / max(total_hrr_vol, 1e-9):10.2f}% | {above:14.1f} | {z[-1] - zc:15.2f}")

    # 2. Check plume horizontal footprint above z = 7.0 m (where dT > 5 K)
    k7 = int(np.searchsorted(z, 7.0))
    hot = (T[:, :, k7:] - T_inf) > 5.0
    ix, iy, _ = np.where(hot)
    print(
        f"\nPlume footprint above z=7.0 m (dT > 5 K): "
        f"x in [{x[ix.min()]:.2f}, {x[ix.max()]:.2f}] m, "
        f"y in [{y[iy.min()]:.2f}, {y[iy.max()]:.2f}] m"
    )

    # 3. Check FDS PRESSURE convention in ambient air (far downwind corner)
    dp_dz_amb = float(np.nanmedian(np.gradient(p[-20:, :, :], dz, axis=2)))
    print(f"Ambient dP/dz = {dp_dz_amb:.4f} Pa/m  (hydrostatic would be {-rho_inf * G:.2f} Pa/m)")
    print(f"FDS VISCOSITY stats above z=7m: median={np.nanmedian(mu[:, :, k7:]):.4e}, "
          f"p95={np.nanpercentile(mu[:, :, k7:], 95):.4e} kg/(m*s)")

    # 4. Crop tightly around plume to evaluate PDE residual floor (trim 2 border cells for finite diff)
    x_lo, x_hi = max(x[0], x[ix.min()] - 1.0), min(x[-1], x[ix.max()] + 1.0)
    y_lo, y_hi = max(y[0], y[iy.min()] - 1.0), min(y[-1], y[iy.max()] + 1.0)
    mx = (x >= x_lo) & (x <= x_hi)
    my = (y >= y_lo) & (y <= y_hi)

    u_c, v_c, w_c = u[np.ix_(mx, my, np.ones(len(z), bool))], v[np.ix_(mx, my, np.ones(len(z), bool))], w[np.ix_(mx, my, np.ones(len(z), bool))]
    T_c, rho_c, p_c = T[np.ix_(mx, my, np.ones(len(z), bool))], rho[np.ix_(mx, my, np.ones(len(z), bool))], p[np.ix_(mx, my, np.ones(len(z), bool))]
    mu_c = mu[np.ix_(mx, my, np.ones(len(z), bool))]
    rho_id_c = rho_inf * (T_inf / T_c)

    print(f"\nCropped plume box for PDE check: x in [{x_lo:.1f}, {x_hi:.1f}], y in [{y_lo:.1f}, {y_hi:.1f}], shape={u_c.shape}")

    for label, rho_use in [("Exact FDS mean rho", rho_c), ("Ideal-gas rho(T_mean)", rho_id_c)]:
        # Continuity: div(rho * u)
        r_mass = (
            np.gradient(rho_use * u_c, dx, axis=0)
            + np.gradient(rho_use * v_c, dy, axis=1)
            + np.gradient(rho_use * w_c, dz, axis=2)
        )
        s_mass = (
            np.abs(np.gradient(rho_use * u_c, dx, axis=0))
            + np.abs(np.gradient(rho_use * v_c, dy, axis=1))
            + np.abs(np.gradient(rho_use * w_c, dz, axis=2))
        )

        # Momentum
        ux, uy, uz = grad3(u_c, dx, dy, dz)
        vx, vy, vz = grad3(v_c, dx, dy, dz)
        wx, wy, wz = grad3(w_c, dx, dy, dz)
        px, py, pz = grad3(p_c, dx, dy, dz)
        fx, fy, fz = div_stress(u_c, v_c, w_c, mu_c, dx, dy, dz)

        adv_x = rho_use * (u_c * ux + v_c * uy + w_c * uz)
        adv_y = rho_use * (u_c * vx + v_c * vy + w_c * vz)
        adv_z = rho_use * (u_c * wx + v_c * wy + w_c * wz)
        buoy_z = (rho_use - rho_inf) * G  # + sign on LHS for g = (0, 0, -G)

        r_mx = adv_x + px - fx
        r_my = adv_y + py - fy
        r_mz = adv_z + pz + buoy_z - fz

        # Energy (source-free): rho*cp*(u.grad T) - div(k_eff grad T), k_eff = mu*cp/Pr_t
        Tx, Ty, Tz = grad3(T_c, dx, dy, dz)
        k_eff = mu_c * CP_J / PR_T
        adv_E = rho_use * CP_J * (u_c * Tx + v_c * Ty + w_c * Tz)
        diff_E = (
            np.gradient(k_eff * Tx, dx, axis=0)
            + np.gradient(k_eff * Ty, dy, axis=1)
            + np.gradient(k_eff * Tz, dz, axis=2)
        )
        r_E = adv_E - diff_E

        print(f"\n=== Relative PDE Residual Floor [{label}] (inside plume dT > 10 K) ===")
        print(f"{'z_cut [m]':>9s} | {'Mass %':>8s} | {'Mom-X %':>8s} | {'Mom-Y %':>8s} | {'Mom-Z %':>8s} | {'Energy %':>9s}")
        print("-" * 64)
        for zc in [6.0, 7.0, 8.0, 9.0]:
            k0 = int(np.searchsorted(z, zc))
            mask = np.zeros_like(T_c, dtype=bool)
            mask[2:-2, 2:-2, k0:-2] = (T_c[2:-2, 2:-2, k0:-2] - T_inf) > 10.0
            _, _, pm = rel_rms(r_mass, s_mass, mask)
            _, _, pmx = rel_rms(r_mx, np.abs(adv_x) + np.abs(px), mask)
            _, _, pmy = rel_rms(r_my, np.abs(adv_y) + np.abs(py), mask)
            _, _, pmz = rel_rms(r_mz, np.abs(adv_z) + np.abs(buoy_z), mask)
            _, _, pE = rel_rms(r_E, np.abs(adv_E) + np.abs(diff_E), mask)
            print(f"{zc:9.1f} | {pm:7.1f}% | {pmx:7.1f}% | {pmy:7.1f}% | {pmz:7.1f}% | {pE:8.1f}%")


if __name__ == "__main__":
    main()