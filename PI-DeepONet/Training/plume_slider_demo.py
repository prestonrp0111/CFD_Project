import base64
import io
from pathlib import Path
import pickle
import sys

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_utils import (
    T_INF,
    load_h5_case,
    sample_multi_drone_flights,
)
from train_pideeponet import (
    CP_AIR,
    RHO_INF,
    encode_branch,
    predict_field_si,
)


def build_or_load_manifold(
    ckpt_path: Path,
    cache_path: Path,
    params: dict,
    static: dict,
    n_drones: int = 2,
    flights_per_case: int = 8,
    duration: float = 2.5,
) -> dict:
    """Compute (or load cached) mean branch_latent and true Qc for each axisymmetric McCaffrey case."""
    if cache_path.exists():
        with cache_path.open("rb") as f:
            cached = pickle.load(f)
        if cached.get("ckpt_path") == str(ckpt_path) and cached.get("n_drones") == n_drones:
            print(f"Loaded cached latent manifold from {cache_path}", flush=True)
            return cached

    encode_fn = jax.jit(lambda b: encode_branch(params, b)[0])
    rng = np.random.default_rng(123)

    h5_paths = [
        p for p in sorted(Path("h5_dataset").glob("*.h5"))
        if not p.name.endswith(".tmp.h5")
        and "wind" not in p.stem.lower()
        and "wide" not in p.stem.lower()
    ]

    entries = []
    for i, p in enumerate(h5_paths, 1):
        print(f"[Manifold {i}/{len(h5_paths)}] Loading {p.stem}...", flush=True)
        case = load_h5_case(p, time_stride=2)
        q_total = float(np.mean(case["hrr_kw"]))
        qc_true = float((1.0 - case["rad_frac"]) * q_total)

        latents = []
        for _ in range(flights_per_case):
            try:
                flight = sample_multi_drone_flights(
                    case, rng, n_drones=n_drones, duration=duration, n_points=64, add_sensor_noise=False
                )
            except RuntimeError:
                continue
            lat = np.asarray(encode_fn(jnp.asarray(flight["branch_input"])))
            latents.append(lat)

        del case
        if not latents:
            continue

        print(f"  -> {p.stem}: Q_total={q_total:.1f} kW, Qc={qc_true:.1f} kW ({len(latents)} flights)", flush=True)
        entries.append({
            "name": p.stem,
            "q_total_kw": q_total,
            "qc_kw": qc_true,
            "latent": np.mean(np.stack(latents, axis=0), axis=0).astype(np.float32),
        })

    entries.sort(key=lambda e: e["qc_kw"])
    payload = {
        "ckpt_path": str(ckpt_path),
        "n_drones": n_drones,
        "entries": entries,
    }
    cache_path.parent.mkdir(exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(payload, f)
    print(f"Saved latent manifold cache to {cache_path}", flush=True)
    return payload


def interpolate_latent(entries: list[dict], qc_query: float) -> np.ndarray:
    """Piecewise-linear interpolation of branch_latent along sorted convective HRR Qc (kW)."""
    qcs = np.array([e["qc_kw"] for e in entries], dtype=np.float32)
    lats = np.stack([e["latent"] for e in entries], axis=0)  # (M, P)

    if qc_query <= qcs[0]:
        return lats[0]
    if qc_query >= qcs[-1]:
        return lats[-1]

    idx = int(np.searchsorted(qcs, qc_query)) - 1
    idx = max(0, min(idx, len(qcs) - 2))
    alpha = float((qc_query - qcs[idx]) / max(qcs[idx + 1] - qcs[idx], 1e-6))
    return (1.0 - alpha) * lats[idx] + alpha * lats[idx + 1]


def main():
    ckpt_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("checkpoints/best_pideeponet.pkl")
    n_drones = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    cache_path = Path("checkpoints/latent_manifold.pkl")

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)

    params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
    static = jax.tree_util.tree_map(jnp.asarray, ckpt["static"])

    manifold = build_or_load_manifold(ckpt_path, cache_path, params, static, n_drones=n_drones)
    entries = manifold["entries"]
    if len(entries) < 2:
        raise RuntimeError("Need at least 2 axisymmetric cases in h5_dataset/ to build Qc slider.")

    duration = 2.5
    xs = np.linspace(-1.0, 1.0, 75, dtype=np.float32)
    zs = np.linspace(0.01, 2.96, 109, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    slice_coords_j = jnp.asarray(np.stack([
        gx.ravel(),
        np.zeros(gx.size, dtype=np.float32),
        gz.ravel(),
        np.full(gx.size, duration, dtype=np.float32),
    ], axis=-1))

    fxs = np.linspace(-0.96, 0.96, 20, dtype=np.float32)
    fys = np.linspace(-0.96, 0.96, 20, dtype=np.float32)
    flux_dA = float((fxs[1] - fxs[0]) * (fys[1] - fys[0]))
    fgx, fgy = np.meshgrid(fxs, fys, indexing="ij")
    flux_coords_j = jnp.asarray(np.stack([
        fgx.ravel(),
        fgy.ravel(),
        np.full(fgx.size, 1.75, dtype=np.float32),
        np.full(fgx.size, duration, dtype=np.float32),
    ], axis=-1))

    @jax.jit
    def eval_from_latent(latent_vec):
        pred_s = jax.vmap(predict_field_si, in_axes=(None, None, None, 0))(params, static, latent_vec, slice_coords_j)
        pred_f = jax.vmap(predict_field_si, in_axes=(None, None, None, 0))(params, static, latent_vec, flux_coords_j)
        return pred_s, pred_f

    def compute_slice_and_flux(qc_val: float):
        lat_j = jnp.asarray(interpolate_latent(entries, qc_val))
        pred_s, pred_f = eval_from_latent(lat_j)
        s_np = np.asarray(pred_s).reshape(len(xs), len(zs), 5)
        T_2d = s_np[..., 3]
        w_2d = s_np[..., 2]

        f_np = np.asarray(pred_f)
        w_p = f_np[:, 2]
        T_p = np.maximum(f_np[:, 3], 220.0)
        rho_p = RHO_INF * (T_INF / T_p)
        qc_int = float(np.sum(rho_p * CP_AIR * (T_p - T_INF) * w_p) * flux_dA / 1000.0)
        return T_2d, w_2d, qc_int

    qc_min = float(entries[0]["qc_kw"])
    qc_max = float(entries[-1]["qc_kw"])
    qc_init = float(np.clip(30.0, qc_min, qc_max))

    print("Compiling JAX trunk evaluator and rendering slider frames...", flush=True)
    T_init, w_init, _ = compute_slice_and_flux(qc_init)

    n_steps = 30
    qc_grid = np.linspace(qc_min, qc_max, n_steps)
    frames_b64 = []
    qc_flux_vals = []

    extent = [float(xs[0]), float(xs[-1]), float(zs[0]), float(zs[-1])]
    fig, (ax_T, ax_w) = plt.subplots(1, 2, figsize=(11.5, 5.2), constrained_layout=True)
    im_T = ax_T.imshow(T_init.T, origin="lower", extent=extent, aspect="auto", cmap="inferno", vmin=T_INF, vmax=520.0)
    ax_T.set_title("Temperature T (K) [y = 0]")
    ax_T.set_xlabel("x (m)")
    ax_T.set_ylabel("z (m)")
    fig.colorbar(im_T, ax=ax_T, fraction=0.046)

    im_w = ax_w.imshow(w_init.T, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=-0.1, vmax=3.8)
    ax_w.set_title("Vertical Velocity w (m/s) [y = 0]")
    ax_w.set_xlabel("x (m)")
    ax_w.set_ylabel("z (m)")
    fig.colorbar(im_w, ax=ax_w, fraction=0.046)
    title_obj = fig.suptitle("", fontsize=12, fontweight="bold")

    for qv in qc_grid:
        T_2d, w_2d, qc_int = compute_slice_and_flux(float(qv))
        im_T.set_data(T_2d.T)
        im_w.set_data(w_2d.T)
        title_obj.set_text(f"Slider Qc = {qv:.1f} kW  |  Integrated CV Flux Qc = {qc_int:.1f} kW")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130)
        frames_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        qc_flux_vals.append(round(qc_int, 2))

    plt.close(fig)

    html_path = Path("eval_outputs_2uav/plume_qc_slider.html")
    html_path.parent.mkdir(exist_ok=True)
    frames_js = "[" + ",".join(f'"data:image/png;base64,{b}"' for b in frames_b64) + "]"
    qcs_js = "[" + ",".join(f"{v:.2f}" for v in qc_grid) + "]"
    flux_js = "[" + ",".join(f"{v:.2f}" for v in qc_flux_vals) + "]"

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>PI-DeepONet Qc Plume Slider</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #111; color: #eee; text-align: center; margin: 20px; }}
  img {{ max-width: 95vw; max-height: 75vh; border-radius: 8px; background: #fff; }}
  .controls {{ margin: 16px auto; max-width: 720px; }}
  input[type=range] {{ width: 100%; cursor: pointer; }}
  .readout {{ font-size: 1.1rem; margin-top: 8px; }}
</style>
</head>
<body>
  <h2>PI-DeepONet Convective Fire Plume Explorer</h2>
  <img id="frame" src="" />
  <div class="controls">
    <input id="slider" type="range" min="0" max="{n_steps - 1}" value="{n_steps // 2}" step="1" />
    <div class="readout" id="readout"></div>
  </div>
<script>
  const frames = {frames_js};
  const qcs = {qcs_js};
  const fluxes = {flux_js};
  const img = document.getElementById("frame");
  const slider = document.getElementById("slider");
  const readout = document.getElementById("readout");
  function render(i) {{
    img.src = frames[i];
    readout.textContent = `Input Qc: ${{qcs[i].toFixed(1)}} kW   |   Integrated CV Flux Qc: ${{fluxes[i].toFixed(1)}} kW`;
  }}
  slider.addEventListener("input", e => render(parseInt(e.target.value, 10)));
  render(parseInt(slider.value, 10));
</script>
</body>
</html>"""
    html_path.write_text(html, encoding="utf-8")
    print(f"Saved interactive slider demo to {html_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()