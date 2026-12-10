from pathlib import Path
import time

# Enable persistent XLA cache BEFORE importing jax so gfx1101 kernels reuse across runs
CACHE_DIR = str(Path.home() / ".cache" / "jax_cache")

import equinox as eqx
import jax

jax.config.update("jax_compilation_cache_dir", CACHE_DIR)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)

import jax.numpy as jnp
import matplotlib
import numpy as np
import optax
from scipy.interpolate import RegularGridInterpolator

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Configuration & Stress-Test Scenarios (CERTEC_04_D3)
# ---------------------------------------------------------------------------
DATA_PATH = Path("/mnt/d/Program Files/CFD_Project_V2/CFD_Project/CERTEC_04_D3/steady_plume_3d.npz")

SCENARIO = "single_sweep"  # options: baseline, noisy, sparse_2alt, single_sweep, single_sweep_noisy

SCENARIOS = {
    "baseline": {
        "z_levels": [8.4, 9.5, 10.6, 11.6],
        "pts_per_loop": 200,
        "pts_climb": 35,
        "noise_u": 0.0,
        "noise_T": 0.0,
        "w_data": 10.0,
        "steps": 8000,
    },
    "noisy": {
        "z_levels": [8.4, 9.5, 10.6, 11.6],
        "pts_per_loop": 200,
        "pts_climb": 35,
        "noise_u": 0.20,   # m/s
        "noise_T": 3.0,    # K
        "w_data": 6.0,     # slightly lower so PDEs smooth sensor noise
        "steps": 8000,
    },
    "sparse_2alt": {
        "z_levels": [8.8, 11.2],
        "pts_per_loop": 180,
        "pts_climb": 70,
        "noise_u": 0.15,   # m/s
        "noise_T": 2.0,    # K
        "w_data": 8.0,
        "steps": 8000,
    },
    "single_sweep": {
        "z_levels": [10.0],
        "pts_per_loop": 92,
        "pts_climb": 0,
        "noise_u": 0.0,
        "noise_T": 0.0,
        "w_data": 10.0,
        "steps": 8000,
    },
    "single_sweep_noisy": {
        "z_levels": [10.0],
        "pts_per_loop": 92,
        "pts_climb": 0,
        "noise_u": 0.20,
        "noise_T": 3.0,
        "w_data": 10.0,
        "steps": 8000,
    },
}

CFG = SCENARIOS[SCENARIO]

OUT_PLOT_WIN = DATA_PATH.parent / f"pinn_vs_fds_certec04_{SCENARIO}.png"
OUT_PLOT_LOCAL = Path.home() / "pinn_plume" / f"pinn_vs_fds_certec04_{SCENARIO}.png"

X_BOUNDS = (-4.0, 5.2)
Y_BOUNDS = (-4.0, 4.0)
Z_BOUNDS = (8.0, 12.0)

G = 9.81
CP_J = 1005.0        # J/(kg*K)
CP_KJ = 1.005        # kJ/(kg*K)
PR_T = 0.5           # FDS turbulent Prandtl number
CHI_R = 0.178        # CERTEC_04_D3 radiative fraction (evaluation only)
FDS_Q_CONV = 10793.8 # kW (evaluation reference)
FDS_HRR = 13343.7    # kW (evaluation reference)

# Characteristic scales for O(1) non-dimensionalization
L0 = 4.0     # m
U0 = 10.0    # m/s
DT0 = 400.0  # K
P0 = 20.0    # Pa
MU0 = 0.5    # kg/(m*s)

# Network & optimizer settings
SEED = 42
NUM_FREQS = 32
FOURIER_SIGMA = 1.5
HIDDEN_WIDTH = 128
HIDDEN_DEPTH = 4
STEPS = CFG["steps"]
LR_INIT = 1e-3
LR_END = 5e-5
N_COL = 2048
N_BC = 256
NOISE_U = CFG["noise_u"]
NOISE_T = CFG["noise_T"]

# Loss weights
W_DATA = CFG["w_data"]
W_MASS = 0.2
W_MOM = 1.0
W_ENG = 1.0
W_BC = 2.0
W_QC = 0.5
W_MU_REG = 1e-3


# ---------------------------------------------------------------------------
# 2. Load Cropped FDS Volume & Generate Synthetic Drone Trajectory
# ---------------------------------------------------------------------------
def load_cropped_fds(path: Path):
    d = np.load(path)
    x_all = d["x"].astype(np.float64)
    y_all = d["y"].astype(np.float64)
    z_all = d["z"].astype(np.float64)

    mx = (x_all >= X_BOUNDS[0]) & (x_all <= X_BOUNDS[1])
    my = (y_all >= Y_BOUNDS[0]) & (y_all <= Y_BOUNDS[1])
    mz = (z_all >= Z_BOUNDS[0]) & (z_all <= Z_BOUNDS[1])
    sl = np.ix_(mx, my, mz)

    x, y, z = x_all[mx], y_all[my], z_all[mz]
    fields = {
        "u": d["U_VELOCITY"][sl].astype(np.float32),
        "v": d["V_VELOCITY"][sl].astype(np.float32),
        "w": d["W_VELOCITY"][sl].astype(np.float32),
        "T": (d["TEMPERATURE"][sl] + 273.15).astype(np.float32),
        "rho": d["DENSITY"][sl].astype(np.float32),
        "p": d["PRESSURE"][sl].astype(np.float32),
        "mu_sgs": d["VISCOSITY"][sl].astype(np.float32),
    }
    meta = {
        "T_inf": float(d["T_inf"]),
        "rho_inf": float(d["rho_inf"]),
        "u_amb": float(d["u_amb"]),
    }
    return x, y, z, fields, meta


def sample_drone_trajectory(x, y, z, fields, seed=SEED):
    rng = np.random.default_rng(seed)
    x_lo, x_hi = float(x[0]) + 0.05, float(x[-1]) - 0.05
    y_lo, y_hi = float(y[0]) + 0.05, float(y[-1]) - 0.05

    if SCENARIO in ("single_sweep", "single_sweep_noisy"):
        # One straight horizontal sampling line through the CFD volume.
        xs = np.linspace(x_lo, x_hi, CFG["pts_per_loop"])
        ys = np.zeros_like(xs)
        zs = np.full_like(xs, CFG["z_levels"][0])
        pts = np.stack([xs, ys, zs], axis=-1).astype(np.float32)
    else:
        z_levels = CFG["z_levels"]
        pts_list = []

        for idx, zl in enumerate(z_levels):
            s = np.linspace(0.0, 2.0 * np.pi, CFG["pts_per_loop"], endpoint=False) + idx * (np.pi / 8.0)
            r = 0.25 + 3.25 * np.abs(np.sin(2.0 * s))
            xs = np.clip(0.30 + r * np.cos(s), x_lo, x_hi)
            ys = np.clip(r * np.sin(s), y_lo, y_hi)
            zs = np.full_like(xs, zl)
            pts_list.append(np.stack([xs, ys, zs], axis=-1))

            if idx < len(z_levels) - 1:
                sc = np.linspace(0.0, 1.0, CFG["pts_climb"], endpoint=False)
                ang = 2.0 * np.pi * sc
                rc = 1.5
                xc = np.clip(0.30 + rc * np.cos(ang), x_lo, x_hi)
                yc = np.clip(rc * np.sin(ang), y_lo, y_hi)
                zc = zl + (z_levels[idx + 1] - zl) * sc
                pts_list.append(np.stack([xc, yc, zc], axis=-1))

        pts = np.concatenate(pts_list, axis=0).astype(np.float32)

    interp_u = RegularGridInterpolator((x, y, z), fields["u"], bounds_error=True)
    interp_v = RegularGridInterpolator((x, y, z), fields["v"], bounds_error=True)
    interp_w = RegularGridInterpolator((x, y, z), fields["w"], bounds_error=True)
    interp_T = RegularGridInterpolator((x, y, z), fields["T"], bounds_error=True)

    u_obs = interp_u(pts).astype(np.float32) + rng.normal(0.0, NOISE_U, len(pts)).astype(np.float32)
    v_obs = interp_v(pts).astype(np.float32) + rng.normal(0.0, NOISE_U, len(pts)).astype(np.float32)
    w_obs = interp_w(pts).astype(np.float32) + rng.normal(0.0, NOISE_U, len(pts)).astype(np.float32)
    T_obs = interp_T(pts).astype(np.float32) + rng.normal(0.0, NOISE_T, len(pts)).astype(np.float32)

    obs = np.stack([u_obs, v_obs, w_obs, T_obs], axis=-1)
    return pts, obs


# ---------------------------------------------------------------------------
# 3. Fourier-Feature 3D RANS-PINN Model (Equinox)
# ---------------------------------------------------------------------------
class FourierRansPINN(eqx.Module):
    layers: list
    xyz_min: tuple = eqx.field(static=True)
    xyz_max: tuple = eqx.field(static=True)
    T_inf: float = eqx.field(static=True)

    def __init__(
        self,
        key,
        xyz_min,
        xyz_max,
        T_inf,
        num_freqs=NUM_FREQS,
        width=HIDDEN_WIDTH,
        depth=HIDDEN_DEPTH,
    ):
        keys = jax.random.split(key, depth + 1)
        in_dim = 3 + 2 * num_freqs
        layers = [eqx.nn.Linear(in_dim, width, key=keys[0])]
        for i in range(1, depth):
            layers.append(eqx.nn.Linear(width, width, key=keys[i]))
        layers.append(eqx.nn.Linear(width, 6, key=keys[depth]))
        self.layers = layers
        self.xyz_min = tuple(float(v) for v in xyz_min)
        self.xyz_max = tuple(float(v) for v in xyz_max)
        self.T_inf = float(T_inf)

    def __call__(self, xyz, B):
        lo = jnp.array(self.xyz_min, dtype=jnp.float32)
        hi = jnp.array(self.xyz_max, dtype=jnp.float32)
        xyz_n = 2.0 * (xyz - lo) / (hi - lo) - 1.0
        proj = xyz_n @ B.T
        h = jnp.concatenate([xyz_n, jnp.sin(proj), jnp.cos(proj)], axis=-1)
        for layer in self.layers[:-1]:
            h = jax.nn.silu(layer(h))
        out = self.layers[-1](h)

        u = U0 * out[0]
        v = U0 * out[1]
        w = U0 * out[2]
        T = 220.0 + jax.nn.softplus((self.T_inf - 220.0) + DT0 * out[3])
        p = P0 * out[4]
        mu_eff = 1e-4 + MU0 * jax.nn.softplus(out[5])
        return jnp.stack([u, v, w, T, p, mu_eff])


# ---------------------------------------------------------------------------
# 4. Exact 3D Steady RANS Residuals via Forward-Mode Autodiff
# ---------------------------------------------------------------------------
def pde_residuals_point(model, B, xyz, T_inf, rho_inf):
    def fields_fn(pt):
        return model(pt, B)

    vals = fields_fn(xyz)
    jac = jax.jacfwd(fields_fn)(xyz)

    u, v, w, T, p, mu_eff = vals
    du, dv, dw, dT, dp = jac[0], jac[1], jac[2], jac[3], jac[4]

    rho = rho_inf * T_inf / T
    div_u = du[0] + dv[1] + dw[2]
    u_dot_dT = u * dT[0] + v * dT[1] + w * dT[2]

    r_mass = rho * div_u - (rho / T) * u_dot_dT

    def diffusive_flux(pt):
        f_vals = fields_fn(pt)
        f_jac = jax.jacfwd(fields_fn)(pt)
        f_du, f_dv, f_dw, f_dT = f_jac[0], f_jac[1], f_jac[2], f_jac[3]
        f_mu = f_vals[5]
        f_div = f_du[0] + f_dv[1] + f_dw[2]

        txx = f_mu * (2.0 * f_du[0] - (2.0 / 3.0) * f_div)
        tyy = f_mu * (2.0 * f_dv[1] - (2.0 / 3.0) * f_div)
        tzz = f_mu * (2.0 * f_dw[2] - (2.0 / 3.0) * f_div)
        txy = f_mu * (f_du[1] + f_dv[0])
        txz = f_mu * (f_du[2] + f_dw[0])
        tyz = f_mu * (f_dv[2] + f_dw[1])

        k_eff = f_mu * CP_J / PR_T
        return jnp.array([
            [txx, txy, txz],
            [txy, tyy, tyz],
            [txz, tyz, tzz],
            [k_eff * f_dT[0], k_eff * f_dT[1], k_eff * f_dT[2]],
        ])

    dflux = jax.jacfwd(diffusive_flux)(xyz)
    div_flux = jnp.einsum("ajj->a", dflux)
    fx, fy, fz, diff_E = div_flux[0], div_flux[1], div_flux[2], div_flux[3]

    adv_x = rho * (u * du[0] + v * du[1] + w * du[2])
    adv_y = rho * (u * dv[0] + v * dv[1] + w * dv[2])
    adv_z = rho * (u * dw[0] + v * dw[1] + w * dw[2])
    buoy_z = (rho - rho_inf) * G

    r_mx = adv_x + dp[0] - fx
    r_my = adv_y + dp[1] - fy
    r_mz = adv_z + dp[2] + buoy_z - fz
    r_E = rho * CP_J * u_dot_dT - diff_E

    s_mass = rho_inf * U0 / L0
    s_mom = rho_inf * (U0 ** 2) / L0
    s_eng = rho_inf * CP_J * U0 * DT0 / L0

    return (
        r_mass / s_mass,
        r_mx / s_mom,
        r_my / s_mom,
        r_mz / s_mom,
        r_E / s_eng,
        mu_eff,
    )


# ---------------------------------------------------------------------------
# 5. Main Training & Full-Volume Evaluation Pipeline
# ---------------------------------------------------------------------------
def main():
    print(f"Scenario: '{SCENARIO}' | noise_u={NOISE_U} m/s, noise_T={NOISE_T} K, z_levels={CFG['z_levels']}")
    print("JAX devices:", jax.devices())
    x, y, z, fields, meta = load_cropped_fds(DATA_PATH)
    T_inf, rho_inf = meta["T_inf"], meta["rho_inf"]
    xyz_min = np.array([x[0], y[0], z[0]], dtype=np.float32)
    xyz_max = np.array([x[-1], y[-1], z[-1]], dtype=np.float32)

    pts_obs_np, val_obs_np = sample_drone_trajectory(x, y, z, fields, seed=SEED)
    print(
        f"Synthetic drone samples: {len(pts_obs_np)} points "
        f"({100.0 * len(pts_obs_np) / fields['T'].size:.2f}% of {fields['T'].size:,} voxels)"
    )
    pts_obs = jnp.asarray(pts_obs_np)
    val_obs = jnp.asarray(val_obs_np)

    nq = 20
    xq = np.linspace(x[0], x[-1], nq)
    yq = np.linspace(y[0], y[-1], nq)
    zq = np.array([8.4, 9.5, 10.6, 11.6], dtype=np.float32)
    dxq = float(xq[1] - xq[0])
    dyq = float(yq[1] - yq[0])
    XQ, YQ, ZQ = np.meshgrid(xq, yq, zq, indexing="ij")
    pts_qc = jnp.asarray(np.stack([XQ, YQ, ZQ], axis=-1).reshape(-1, 3), dtype=jnp.float32)

    key = jax.random.PRNGKey(SEED)
    key, k_model, k_B = jax.random.split(key, 3)
    B = jax.random.normal(k_B, (NUM_FREQS, 3), dtype=jnp.float32) * FOURIER_SIGMA
    model = FourierRansPINN(k_model, xyz_min, xyz_max, T_inf)

    schedule = optax.cosine_decay_schedule(init_value=LR_INIT, decay_steps=STEPS, alpha=LR_END / LR_INIT)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    xyz_min_j = jnp.asarray(xyz_min)
    xyz_max_j = jnp.asarray(xyz_max)

    def loss_fn(model, col_pts, bc_pts):
        pred_obs = jax.vmap(lambda pt: model(pt, B))(pts_obs)
        du = (pred_obs[:, 0] - val_obs[:, 0]) / U0
        dv = (pred_obs[:, 1] - val_obs[:, 1]) / U0
        dw = (pred_obs[:, 2] - val_obs[:, 2]) / U0
        dT = (pred_obs[:, 3] - val_obs[:, 3]) / DT0
        l_data = jnp.mean(du**2 + dv**2 + dw**2 + 2.0 * dT**2)

        rm, rmx, rmy, rmz, rE, mu_c = jax.vmap(
            lambda pt: pde_residuals_point(model, B, pt, T_inf, rho_inf)
        )(col_pts)
        l_mass = jnp.mean(rm**2)
        l_mom = jnp.mean(rmx**2 + rmy**2 + rmz**2) / 3.0
        l_eng = jnp.mean(rE**2)
        l_mu = jnp.mean(mu_c**2)

        pred_bc = jax.vmap(lambda pt: model(pt, B))(bc_pts)
        l_bc = jnp.mean((pred_bc[:, 4] / P0) ** 2 + ((pred_bc[:, 3] - T_inf) / DT0) ** 2)

        pred_qc = jax.vmap(lambda pt: model(pt, B))(pts_qc).reshape(nq, nq, len(zq), 6)
        w_q = pred_qc[..., 2]
        T_q = pred_qc[..., 3]
        rho_q = rho_inf * T_inf / T_q
        qc_planes = jnp.sum(rho_q * CP_KJ * w_q * (T_q - T_inf), axis=(0, 1)) * dxq * dyq
        l_qc = jnp.var(qc_planes / 10000.0)

        total = (
            W_DATA * l_data
            + W_MASS * l_mass
            + W_MOM * l_mom
            + W_ENG * l_eng
            + W_BC * l_bc
            + W_QC * l_qc
            + W_MU_REG * l_mu
        )
        aux = (l_data, l_mass, l_mom, l_eng, l_bc, l_qc, jnp.mean(qc_planes), jnp.median(mu_c))
        return total, aux

    @eqx.filter_jit
    def train_step(model, opt_state, step_key):
        k1, k2 = jax.random.split(step_key)
        col_pts = jax.random.uniform(k1, (N_COL, 3), minval=xyz_min_j, maxval=xyz_max_j)
        bc_yz = jax.random.uniform(k2, (N_BC, 2), minval=xyz_min_j[1:], maxval=xyz_max_j[1:])
        bc_x = jnp.full((N_BC, 1), xyz_max_j[0], dtype=jnp.float32)
        bc_pts = jnp.concatenate([bc_x, bc_yz], axis=-1)

        (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model, col_pts, bc_pts)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss, aux

    print("\nCompiling/loading JIT training step...")
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        key, sk = jax.random.split(key)
        model, opt_state, loss, aux = train_step(model, opt_state, sk)
        if step == 1:
            jax.block_until_ready(loss)
            print(f"Step 1 ready in {time.perf_counter() - t0:.1f}s. Starting training loop...")
            t_train = time.perf_counter()
        if step == 1 or step % 1000 == 0 or step == STEPS:
            l_data, l_mass, l_mom, l_eng, l_bc, l_qc, qc_mean, mu_med = [float(a) for a in aux]
            print(
                f"Step {step:5d}/{STEPS} | tot={float(loss):.4e} | data={l_data:.4e} | "
                f"mom={l_mom:.3e} eng={l_eng:.3e} | Q_c={qc_mean:7.1f} kW | mu_med={mu_med:.3f}"
            )

    print(f"Training completed in {time.perf_counter() - t_train:.1f}s.")

    # Full unseen 3D volume evaluation
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    pts_all = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)

    @eqx.filter_jit
    def predict_batch(m, pts):
        return jax.vmap(lambda pt: m(pt, B))(pts)

    preds = []
    chunk = 8192
    for i in range(0, len(pts_all), chunk):
        preds.append(np.asarray(predict_batch(model, jnp.asarray(pts_all[i : i + chunk]))))
    pred_vol = np.concatenate(preds, axis=0).reshape(fields["T"].shape + (6,))

    u_p, v_p, w_p, T_p, p_p, mu_p = [pred_vol[..., i] for i in range(6)]
    rho_p = rho_inf * T_inf / T_p

    core = (fields["T"] - T_inf) > 20.0
    print(f"\n=== Full Unseen 3D Volume Validation [{SCENARIO}] ===")
    for name, pred, true, unit in [
        ("U-vel", u_p, fields["u"], "m/s"),
        ("V-vel", v_p, fields["v"], "m/s"),
        ("W-vel", w_p, fields["w"], "m/s"),
        ("Temp ", T_p, fields["T"], "K"),
    ]:
        rmse_all = float(np.sqrt(np.mean((pred - true) ** 2)))
        rmse_core = float(np.sqrt(np.mean((pred[core] - true[core]) ** 2)))
        mae_core = float(np.mean(np.abs(pred[core] - true[core])))
        print(
            f"  {name} | All RMSE: {rmse_all:6.2f} {unit} | "
            f"Core (dT>20K) RMSE: {rmse_core:6.2f} {unit}, MAE: {mae_core:6.2f} {unit}"
        )

    dx, dy = float(np.median(np.diff(x))), float(np.median(np.diff(y)))
    qc_pinn_z = np.sum(rho_p * CP_KJ * w_p * (T_p - T_inf), axis=(0, 1)) * dx * dy
    qc_fds_z = np.sum(fields["rho"] * CP_KJ * fields["w"] * (fields["T"] - T_inf), axis=(0, 1)) * dx * dy

    qc_pinn_mean = float(np.mean(qc_pinn_z))
    hrr_pinn_est = qc_pinn_mean / (1.0 - CHI_R)
    print("\n=== Fire HRR Recovery (Blind to True HRR During Training) ===")
    print(f"  FDS Mean Q_c(z) [8-12m] : {np.mean(qc_fds_z):8.1f} kW  (FDS Q_CONV = {FDS_Q_CONV:.1f} kW)")
    print(f"  PINN Mean Q_c(z)[8-12m] : {qc_pinn_mean:8.1f} kW  (std across z = {np.std(qc_pinn_z):.1f} kW)")
    print(
        f"  PINN Inferred Total HRR : {hrr_pinn_est:8.1f} kW  "
        f"(FDS HRR = {FDS_HRR:.1f} kW, err = {100.0 * (hrr_pinn_est - FDS_HRR) / FDS_HRR:+.2f}%)"
    )

    # Save visual comparison
    iy0 = int(np.argmin(np.abs(y - 0.0)))
    iz10 = int(np.argmin(np.abs(z - 10.0)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)

    t_vmax = max(float(np.max(fields["T"][:, iy0, :])), float(np.max(T_p[:, iy0, :])))
    im0 = axes[0, 0].pcolormesh(x, z, fields["T"][:, iy0, :].T, shading="auto", cmap="inferno", vmin=T_inf, vmax=t_vmax)
    axes[0, 0].set_title(f"FDS Temp [K] (y={y[iy0]:.2f} m)")
    axes[0, 0].set_xlabel("x [m]"); axes[0, 0].set_ylabel("z [m]")
    fig.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].pcolormesh(x, z, T_p[:, iy0, :].T, shading="auto", cmap="inferno", vmin=T_inf, vmax=t_vmax)
    near_y0 = np.abs(pts_obs_np[:, 1] - y[iy0]) < 0.35
    axes[0, 1].scatter(pts_obs_np[near_y0, 0], pts_obs_np[near_y0, 2], s=8, c="cyan", alpha=0.8, label="Drone pts")
    axes[0, 1].set_title(f"PINN Temp [K] [{SCENARIO}]")
    axes[0, 1].set_xlabel("x [m]"); axes[0, 1].legend(loc="upper right", fontsize=8)
    fig.colorbar(im1, ax=axes[0, 1])

    im2 = axes[0, 2].pcolormesh(x, z, mu_p[:, iy0, :].T, shading="auto", cmap="viridis")
    axes[0, 2].set_title(f"PINN Learned mu_eff [kg/(m·s)]")
    axes[0, 2].set_xlabel("x [m]")
    fig.colorbar(im2, ax=axes[0, 2])

    w_vmax = max(float(np.max(fields["w"][:, :, iz10])), float(np.max(w_p[:, :, iz10])))
    im3 = axes[1, 0].pcolormesh(x, y, fields["w"][:, :, iz10].T, shading="auto", cmap="plasma", vmin=-1.0, vmax=w_vmax)
    axes[1, 0].set_title(f"FDS W-vel [m/s] (z={z[iz10]:.2f} m)")
    axes[1, 0].set_xlabel("x [m]"); axes[1, 0].set_ylabel("y [m]")
    fig.colorbar(im3, ax=axes[1, 0])

    im4 = axes[1, 1].pcolormesh(x, y, w_p[:, :, iz10].T, shading="auto", cmap="plasma", vmin=-1.0, vmax=w_vmax)
    near_z10 = np.abs(pts_obs_np[:, 2] - z[iz10]) < 0.7
    axes[1, 1].scatter(pts_obs_np[near_z10, 0], pts_obs_np[near_z10, 1], s=6, c="cyan", alpha=0.7)
    axes[1, 1].set_title(f"PINN W-vel [m/s] [{SCENARIO}]")
    axes[1, 1].set_xlabel("x [m]")
    fig.colorbar(im4, ax=axes[1, 1])

    axes[1, 2].plot(z, qc_fds_z, "k-", lw=2, label="FDS Q_c(z)")
    axes[1, 2].plot(z, qc_pinn_z, "r--", lw=2, label="PINN Q_c(z)")
    axes[1, 2].axhline(FDS_Q_CONV, color="gray", ls=":", label=f"FDS Q_CONV ({FDS_Q_CONV:.0f} kW)")
    axes[1, 2].set_title(f"Q_c(z) [{SCENARIO}] (HRR err: {100.0*(hrr_pinn_est-FDS_HRR)/FDS_HRR:+.1f}%)")
    axes[1, 2].set_xlabel("z [m]"); axes[1, 2].set_ylabel("Q_c [kW]")
    axes[1, 2].legend(fontsize=8); axes[1, 2].grid(True, alpha=0.3)

    OUT_PLOT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PLOT_LOCAL, dpi=150)
    try:
        fig.savefig(OUT_PLOT_WIN, dpi=150)
        print(f"\nSaved comparison plot to:\n  {OUT_PLOT_LOCAL}\n  {OUT_PLOT_WIN}")
    except OSError:
        print(f"\nSaved comparison plot to: {OUT_PLOT_LOCAL}")


if __name__ == "__main__":
    main()