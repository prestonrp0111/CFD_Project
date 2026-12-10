from pathlib import Path
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from data_utils import (
    build_fixed_validation_batches,
    load_h5_case,
    sample_batch,
)

# ==================== PHYSICAL & NON-DIMENSIONAL SCALES ====================
L0 = 1.0            # Reference length (m)
U0 = 3.0            # Reference velocity (m/s)
T0_TIME = L0 / U0   # Coupled convective timescale (s)
T_INF = 293.15      # Ambient temperature (K)
DT0 = 100.0         # Reference temperature rise (K)
RHO_INF = 1.204     # Ambient air density (kg/m^3)
CP_AIR = 1005.0     # Specific heat of air (J/(kg*K))
P0 = RHO_INF * U0**2
QC0 = 30.0          # Reference convective HRR (kW)
G = 9.81            # Gravity (m/s^2)

# Molecular + LES Smagorinsky SGS parameters (grid spacing ~2.7 cm)
NU_AIR = 1.5e-5
PR_AIR = 0.71
PR_TURB = 0.50
CS_SMAG = 0.17
DELTA_GRID = 0.027

# PDE residual normalization scales -> O(1) gradients
SCALE_MASS = RHO_INF * U0 / L0
SCALE_MOM = RHO_INF * U0**2 / L0
SCALE_ENG = U0 * DT0 / L0


# ==================== INITIALIZATION HELPERS ====================
def _glorot_linear(key: jax.Array, d_in: int, d_out: int) -> tuple[jax.Array, jax.Array]:
    limit = jnp.sqrt(6.0 / (d_in + d_out))
    w = jax.random.uniform(key, (d_in, d_out), minval=-limit, maxval=limit)
    b = jnp.zeros((d_out,), dtype=jnp.float32)
    return w, b


def _init_mlp(key: jax.Array, dims: list[int]) -> list[tuple[jax.Array, jax.Array]]:
    keys = jax.random.split(key, len(dims) - 1)
    return [_glorot_linear(k, d_in, d_out) for k, d_in, d_out in zip(keys, dims[:-1], dims[1:])]


def _init_conv1d(key: jax.Array, k_size: int, c_in: int, c_out: int) -> tuple[jax.Array, jax.Array]:
    limit = jnp.sqrt(6.0 / (k_size * c_in + c_out))
    w = jax.random.uniform(key, (k_size, c_in, c_out), minval=-limit, maxval=limit)
    b = jnp.zeros((c_out,), dtype=jnp.float32)
    return w, b


def _apply_conv1d(wb: tuple[jax.Array, jax.Array], x: jax.Array) -> jax.Array:
    w, b = wb
    y = jax.lax.conv_general_dilated(
        lhs=x[None, ...],
        rhs=w,
        window_strides=(1,),
        padding="SAME",
        dimension_numbers=("NWC", "WIO", "NWC"),
    )[0]
    return y + b


def _apply_mlp(layers: list[tuple[jax.Array, jax.Array]], x: jax.Array, act=jax.nn.silu) -> jax.Array:
    for w, b in layers[:-1]:
        x = act(x @ w + b)
    w_last, b_last = layers[-1]
    return x @ w_last + b_last


def init_model(
    key: jax.Array,
    latent_dim: int = 128,
    trunk_width: int = 160,
    trunk_depth: int = 4,
    fourier_space_dim: int = 48,
    fourier_time_dim: int = 16,
) -> tuple[dict, dict]:
    """
    Returns:
        params: trainable weights (passed to Optax)
        static: frozen anisotropic Fourier projection matrices (smooth in z, sharp in x/y)
    """
    keys = jax.random.split(key, 12)

    # Anisotropic frequencies: resolve narrow radial plume in (x,y) without ringing in z
    aniso = jnp.array([[1.0], [1.0], [0.5]], dtype=jnp.float32)
    b_space = jnp.concatenate([
        jax.random.normal(keys[0], (3, fourier_space_dim // 2)) * 0.35 * aniso,
        jax.random.normal(keys[1], (3, fourier_space_dim // 2)) * 1.10 * aniso,
    ], axis=-1)
    b_time = jnp.concatenate([
        jax.random.normal(keys[2], (1, fourier_time_dim // 2)) * 0.25,
        jax.random.normal(keys[3], (1, fourier_time_dim // 2)) * 0.75,
    ], axis=-1)
    static = {"B_space": b_space, "B_time": b_time}

    trunk_in_dim = 4 + 2 * (fourier_space_dim + fourier_time_dim)

    params = {
        # Permutation-invariant multi-drone branch: shared 1D-Conv per drone -> global Mean/Max pool
        "branch_in": _glorot_linear(keys[4], 8, 128),
        "branch_conv1": _init_conv1d(keys[5], 5, 128, 128),
        "branch_conv2": _init_conv1d(keys[6], 5, 128, 128),
        "branch_pool_mlp": _init_mlp(keys[7], [256, 160, latent_dim]),
        "qc_head_mlp": _init_mlp(keys[8], [latent_dim, 64, 1]),
        # Trunk: Gated Modified-MLP (Wang et al.) with tanh for smooth 2nd derivatives
        "trunk_U": _glorot_linear(keys[9], trunk_in_dim, trunk_width),
        "trunk_V": _glorot_linear(keys[10], trunk_in_dim, trunk_width),
        "trunk_layers": _init_mlp(
            keys[11], [trunk_in_dim] + [trunk_width] * trunk_depth + [5 * latent_dim]
        ),
        "field_bias": jnp.zeros((5,), dtype=jnp.float32),
    }
    return params, static


# ==================== FORWARD PASS ====================
def encode_branch(params: dict, branch_input: jax.Array) -> tuple[jax.Array, jax.Array]:
    """
    Accepts either:
      - single drone: (N_pts, 8)
      - multi-drone swarm: (K_drones, N_pts, 8)
    in SI units -> [x, y, z, tau, u, v, w, T].
    Returns: (branch_latent (P,), qc_pred_kw scalar)
    """
    shift = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, T_INF], dtype=jnp.float32)
    scale = jnp.array([L0, L0, L0, T0_TIME, U0, U0, U0, DT0], dtype=jnp.float32)

    def _encode_one_drone(seq: jax.Array) -> jax.Array:
        x = (seq - shift) / scale
        w_in, b_in = params["branch_in"]
        h = jax.nn.silu(x @ w_in + b_in)
        h = h + jax.nn.silu(_apply_conv1d(params["branch_conv1"], h))
        h = h + jax.nn.silu(_apply_conv1d(params["branch_conv2"], h))
        return h  # (N_pts, 128)

    if branch_input.ndim == 2:
        h_flat = _encode_one_drone(branch_input)
    else:
        h_all = jax.vmap(_encode_one_drone)(branch_input)  # (K, N_pts, 128)
        h_flat = h_all.reshape(-1, h_all.shape[-1])        # (K * N_pts, 128)

    pooled = jnp.concatenate([jnp.mean(h_flat, axis=0), jnp.max(h_flat, axis=0)], axis=-1)
    branch_latent = _apply_mlp(params["branch_pool_mlp"], pooled, act=jax.nn.silu)

    qc_norm = jax.nn.softplus(_apply_mlp(params["qc_head_mlp"], branch_latent, act=jax.nn.silu)[0])
    return branch_latent, qc_norm * QC0


def predict_field_si(
    params: dict,
    static: dict,
    branch_latent: jax.Array,
    coords_si: jax.Array,
) -> jax.Array:
    """Predict [u, v, w, T, p_tilde] in SI units at [x, y, z, tau]."""
    p_dim = branch_latent.shape[0]
    q_norm = coords_si / jnp.array([L0, L0, L0, T0_TIME], dtype=jnp.float32)

    proj_s = 2.0 * jnp.pi * (q_norm[:3] @ static["B_space"])
    proj_t = 2.0 * jnp.pi * (q_norm[3:4] @ static["B_time"])
    t_in = jnp.concatenate(
        [q_norm, jnp.sin(proj_s), jnp.cos(proj_s), jnp.sin(proj_t), jnp.cos(proj_t)],
        axis=-1,
    )

    w_u, b_u = params["trunk_U"]
    w_v, b_v = params["trunk_V"]
    U = jnp.tanh(t_in @ w_u + b_u)
    V = jnp.tanh(t_in @ w_v + b_v)

    layers = params["trunk_layers"]
    w0, b0 = layers[0]
    h = jnp.tanh(t_in @ w0 + b0)
    for w_l, b_l in layers[1:-1]:
        z = jnp.tanh(h @ w_l + b_l)
        h = (1.0 - z) * U + z * V

    w_out, b_out = layers[-1]
    trunk_out = (h @ w_out + b_out).reshape(5, p_dim)

    pred_norm = (trunk_out @ branch_latent) / jnp.sqrt(p_dim) + params["field_bias"]

    u = pred_norm[0] * U0
    v = pred_norm[1] * U0
    w = pred_norm[2] * U0
    T = T_INF + DT0 * (jax.nn.softplus(pred_norm[3] + 1.0) - jax.nn.softplus(1.0))
    p_tilde = pred_norm[4] * P0
    return jnp.array([u, v, w, T, p_tilde], dtype=jnp.float32)


# ==================== UNSTEADY LOW-MACH LES RESIDUALS ====================
def low_mach_residuals(
    params: dict,
    static: dict,
    branch_latent: jax.Array,
    coords_si: jax.Array,
) -> jax.Array:
    """Scaled [mass, mom_x, mom_y, mom_z, energy] Low-Mach Navier-Stokes residuals at [x, y, z, tau]."""
    u, v, w, T, _ = predict_field_si(params, static, branch_latent, coords_si)
    T_safe = jnp.maximum(T, 220.0)
    rho = RHO_INF * (T_INF / T_safe)

    J = jax.jacfwd(lambda c: predict_field_si(params, static, branch_latent, c))(coords_si)
    du_dx, du_dy, du_dz, du_dt = J[0]
    dv_dx, dv_dy, dv_dz, dv_dt = J[1]
    dw_dx, dw_dy, dw_dz, dw_dt = J[2]
    dT_dx, dT_dy, dT_dz, dT_dt = J[3]
    dp_dx, dp_dy, dp_dz, _     = J[4]

    drho_dt = -(rho / T_safe) * dT_dt
    drho_dx = -(rho / T_safe) * dT_dx
    drho_dy = -(rho / T_safe) * dT_dy
    drho_dz = -(rho / T_safe) * dT_dz

    # 1. Variable-density Continuity
    div_u = du_dx + dv_dy + dw_dz
    r_mass = drho_dt + rho * div_u + (u * drho_dx + v * drho_dy + w * drho_dz)

    # Smagorinsky SGS eddy viscosity
    s_xy = 0.5 * (du_dy + dv_dx)
    s_xz = 0.5 * (du_dz + dw_dx)
    s_yz = 0.5 * (dv_dz + dw_dy)
    s_mag = jnp.sqrt(
        2.0 * (du_dx**2 + dv_dy**2 + dw_dz**2 + 2.0 * (s_xy**2 + s_xz**2 + s_yz**2)) + 1e-8
    )
    nu_t = jax.lax.stop_gradient(jnp.minimum((CS_SMAG * DELTA_GRID) ** 2 * s_mag, 0.05))
    mu_eff = rho * (NU_AIR + nu_t)
    alpha_eff = (NU_AIR / PR_AIR) + (nu_t / PR_TURB)

    tau = coords_si[3]
    def spatial_fn(xyz):
        return predict_field_si(params, static, branch_latent, jnp.array([xyz[0], xyz[1], xyz[2], tau]))[:4]

    H = jax.jacfwd(jax.jacfwd(spatial_fn))(coords_si[:3])
    lap_u, lap_v, lap_w, lap_T = jnp.trace(H, axis1=-2, axis2=-1)
    grad_div_u = H[0, 0, :] + H[1, 1, :] + H[2, 2, :]

    # 2. Variable-density Buoyant Low-Mach Momentum
    r_mom_x = (
        rho * (du_dt + u * du_dx + v * du_dy + w * du_dz)
        + dp_dx
        - mu_eff * (lap_u + (1.0 / 3.0) * grad_div_u[0])
    )
    r_mom_y = (
        rho * (dv_dt + u * dv_dx + v * dv_dy + w * dv_dz)
        + dp_dy
        - mu_eff * (lap_v + (1.0 / 3.0) * grad_div_u[1])
    )
    r_mom_z = (
        rho * (dw_dt + u * dw_dx + v * dw_dy + w * dw_dz)
        + dp_dz
        + (rho - RHO_INF) * G
        - mu_eff * (lap_w + (1.0 / 3.0) * grad_div_u[2])
    )

    # 3. Non-reacting Thermal Energy
    r_eng = (dT_dt + u * dT_dx + v * dT_dy + w * dT_dz) - alpha_eff * lap_T

    return jnp.array([
        r_mass / SCALE_MASS,
        r_mom_x / SCALE_MOM,
        r_mom_y / SCALE_MOM,
        r_mom_z / SCALE_MOM,
        r_eng / SCALE_ENG,
    ], dtype=jnp.float32)


batch_encode_branch = jax.vmap(encode_branch, in_axes=(None, 0))
batch_predict_field = jax.vmap(
    jax.vmap(predict_field_si, in_axes=(None, None, None, 0)),
    in_axes=(None, None, 0, 0),
)
batch_residuals = jax.vmap(
    jax.vmap(low_mach_residuals, in_axes=(None, None, None, 0)),
    in_axes=(None, None, 0, 0),
)


# ==================== LOSS, TRAIN & EVAL STEPS ====================
def compute_loss(
    params: dict,
    static: dict,
    batch: dict,
    w_pde: jax.Array,
    w_plume: float = 2.0,
    w_qc: float = 1.0,
    w_flux: float = 1.0,
) -> tuple[jax.Array, dict]:
    branch_latent, qc_pred = batch_encode_branch(params, batch["branch_input"])

    # 1. Supervised 3D plume field (u, v, w, T)
    pred = batch_predict_field(params, static, branch_latent, batch["sup_coords"])
    err_uvwT = pred[..., :4] - batch["sup_targets"]
    scale_uvwT = jnp.array([U0, U0, U0, DT0], dtype=jnp.float32)
    loss_plume = jnp.mean((err_uvwT / scale_uvwT) ** 2)

    # 2. Supervised convective HRR (Q_c) with relative normalization
    qc_ref = jnp.maximum(batch["qc_target"], 5.0)
    loss_qc = jnp.mean(((qc_pred - batch["qc_target"]) / qc_ref) ** 2)

    # 3. Random-altitude Control-Volume Convective Enthalpy Flux Balance
    flux_pred = batch_predict_field(params, static, branch_latent, batch["flux_coords"])
    w_plane = flux_pred[..., 2]
    T_plane = jnp.maximum(flux_pred[..., 3], 220.0)
    rho_plane = RHO_INF * (T_INF / T_plane)
    qc_flux_kw = (
        jnp.sum(rho_plane * CP_AIR * (T_plane - T_INF) * w_plane, axis=-1) * batch["flux_dA"] / 1000.0
    )
    loss_flux = jnp.mean(((qc_flux_kw - batch["qc_target"]) / qc_ref) ** 2)

    # 4. Unsteady Low-Mach Navier-Stokes residuals strictly inside pde_mask
    res = batch_residuals(params, static, branch_latent, batch["colloc_coords"])
    loss_pde = jnp.mean(res ** 2)

    total = w_plume * loss_plume + w_qc * loss_qc + w_flux * loss_flux + w_pde * loss_pde

    metrics = {
        "total": total,
        "plume": loss_plume,
        "pde": loss_pde,
        "flux": loss_flux,
        "qc_mae_kw": jnp.mean(jnp.abs(qc_pred - batch["qc_target"])),
        "qc_flux_mae_kw": jnp.mean(jnp.abs(qc_flux_kw - batch["qc_target"])),
        "T_rmse_k": jnp.sqrt(jnp.mean(err_uvwT[..., 3] ** 2)),
        "vel_rmse": jnp.sqrt(jnp.mean(err_uvwT[..., :3] ** 2)),
    }
    return total, metrics


def make_steps(static: dict, optimizer: optax.GradientTransformation):
    @jax.jit
    def train_step(params, opt_state, batch, w_pde):
        (_, metrics), grads = jax.value_and_grad(compute_loss, has_aux=True)(
            params, static, batch, w_pde
        )
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, metrics

    @jax.jit
    def eval_step(params, batch, w_pde):
        _, metrics = compute_loss(params, static, batch, w_pde)
        return metrics

    return train_step, eval_step


def augment_rotation_z(batch: dict, rng: np.random.Generator) -> dict:
    """Enforce exact SO(2) rotational invariance of Low-Mach Navier-Stokes around gravity (z-axis)."""
    B = batch["branch_input"].shape[0]
    theta = rng.uniform(0.0, 2.0 * np.pi, size=(B,)).astype(np.float32)

    def rot_xy(arr: np.ndarray, ix: int = 0, iy: int = 1) -> None:
        shape = (B,) + (1,) * (arr.ndim - 2)
        c = np.cos(theta).reshape(shape)
        s = np.sin(theta).reshape(shape)
        x, y = arr[..., ix].copy(), arr[..., iy].copy()
        arr[..., ix] = c * x - s * y
        arr[..., iy] = s * x + c * y

    out = {k: v.copy() for k, v in batch.items()}
    rot_xy(out["branch_input"], 0, 1)  # (x, y)
    rot_xy(out["branch_input"], 4, 5)  # (u, v)
    rot_xy(out["sup_coords"], 0, 1)
    rot_xy(out["sup_targets"], 0, 1)
    rot_xy(out["colloc_coords"], 0, 1)
    rot_xy(out["flux_coords"], 0, 1)
    return out


def to_jax_batch(np_batch: dict) -> dict:
    return {k: jnp.asarray(v) for k, v in np_batch.items()}


def save_checkpoint(path: Path, params: dict, static: dict, step: int, val_metrics: dict) -> None:
    payload = {
        "params": jax.device_get(params),
        "static": jax.device_get(static),
        "step": step,
        "val_metrics": {k: float(v) for k, v in val_metrics.items()},
    }
    with path.open("wb") as f:
        pickle.dump(payload, f)


# ==================== MAIN ====================
def main():
    h5_paths = [
        p for p in sorted(Path("h5_dataset").glob("*.h5"))
        if not p.name.endswith(".tmp.h5")
    ]
    if not h5_paths:
        raise FileNotFoundError("No .h5 files found in h5_dataset/. Run from ~/CFD_Project.")

    # Hold out 22 kW (experimental benchmark), 90 kW (OOD extrapolation), 33 wide/wind (geom/wind OOD)
    # To bracket 6-90 kW instead, replace "_90_kw", "_90kw" below with "57_kw", "57kw".
    test_tags = (
        "_22", "22_kw", "22kw",
        "_90_kw", "_90kw",
        "33_kw_wide", "33_kw_wind",
    )
    val_tags = ("39_kw", "39kw")

    def matches_any(path: Path, tags: tuple[str, ...]) -> bool:
        name = path.stem.lower()
        return any(tag in name for tag in tags)

    test_paths = [p for p in h5_paths if matches_any(p, test_tags)]
    val_paths = [p for p in h5_paths if not matches_any(p, test_tags) and matches_any(p, val_tags)]
    train_paths = [p for p in h5_paths if p not in test_paths and p not in val_paths]

    if not val_paths and len(train_paths) > 1:
        val_paths = [train_paths.pop(len(train_paths) // 2)]

    n_drones = 2
    print(f"Devices: {jax.devices()} | Cooperative UAVs: {n_drones}")
    print(f"Train ({len(train_paths)}): {[p.stem for p in train_paths]}")
    print(f"Val   ({len(val_paths)}):   {[p.stem for p in val_paths]}")
    print(f"Test  ({len(test_paths)}) [HELD OUT]: {[p.stem for p in test_paths]}")

    train_cases = [load_h5_case(p) for p in train_paths]
    val_cases = [load_h5_case(p) for p in val_paths]

    val_batches = (
        [to_jax_batch(b) for b in build_fixed_validation_batches(val_cases, n_batches=6, n_drones=n_drones)]
        if val_cases
        else []
    )

    rng = np.random.default_rng(42)
    params, static = init_model(jax.random.PRNGKey(0), latent_dim=128)

    total_steps = 20_000
    pde_warmup_steps = 2_000
    w_pde_max = 1.5

    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-5, peak_value=1e-3, warmup_steps=500, decay_steps=total_steps, end_value=1e-5
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(lr_schedule, weight_decay=1e-3),
    )
    opt_state = optimizer.init(params)
    train_step, eval_step = make_steps(static, optimizer)

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    best_val_loss = float("inf")
    t0 = time.time()

    for step in range(1, total_steps + 1):
        w_pde = jnp.float32(w_pde_max * min(1.0, step / pde_warmup_steps))
        batch_np = augment_rotation_z(
            sample_batch(train_cases, rng, batch_size=8, n_drones=n_drones), rng
        )
        batch = to_jax_batch(batch_np)
        params, opt_state, m = train_step(params, opt_state, batch, w_pde)

        if step == 1 or step % 250 == 0:
            elapsed = time.time() - t0
            print(
                f"[Train {step:5d}/{total_steps}] w_pde={float(w_pde):.2f} | "
                f"Loss={m['total']:.4f} | Plume={m['plume']:.4f} | PDE={m['pde']:.4f} | "
                f"Flux={m['flux']:.4f} | T_RMSE={m['T_rmse_k']:.1f}K | "
                f"U_RMSE={m['vel_rmse']:.2f}m/s | Qc_MAE={m['qc_mae_kw']:.2f}kW | "
                f"Qc_Flux_MAE={m['qc_flux_mae_kw']:.2f}kW | {elapsed:.1f}s"
            )

        if val_batches and (step % 1_000 == 0 or step == total_steps):
            val_m_list = [eval_step(params, vb, jnp.float32(w_pde_max)) for vb in val_batches]
            val_m = {k: float(np.mean([float(x[k]) for x in val_m_list])) for k in val_m_list[0]}
            print(
                f"  >>> [VAL {step:5d}] Plume={val_m['plume']:.4f} | PDE={val_m['pde']:.4f} | "
                f"T_RMSE={val_m['T_rmse_k']:.1f}K | U_RMSE={val_m['vel_rmse']:.2f}m/s | "
                f"Qc_MAE={val_m['qc_mae_kw']:.2f}kW | Qc_Flux_MAE={val_m['qc_flux_mae_kw']:.2f}kW"
            )
            # Prioritize 3D plume accuracy + physical control-volume flux conservation
            val_score = (
                2.0 * val_m["plume"]
                + 1.0 * val_m["qc_flux_mae_kw"] / QC0
                + 0.4 * val_m["qc_mae_kw"] / QC0
            )
            if val_score < best_val_loss:
                best_val_loss = val_score
                save_checkpoint(ckpt_dir / "best_pideeponet.pkl", params, static, step, val_m)
                print(f"  >>> Saved new best checkpoint to {ckpt_dir / 'best_pideeponet.pkl'}")

    save_checkpoint(ckpt_dir / "final_pideeponet.pkl", params, static, total_steps, m)
    print("Training complete.")


if __name__ == "__main__":
    main()