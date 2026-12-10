
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = Path(
    "/mnt/d/Program Files/CFD_Project_V2/CFD_Project/"
    "CERTEC_04_D3/steady_plume_3d.npz"
)

X_BOUNDS = (-4.0, 5.2)
Y_BOUNDS = (-4.0, 4.0)
Z_BOUNDS = (8.0, 12.0)

# Load FDS data
d = np.load(DATA_PATH)

x = d["x"]
y = d["y"]
z = d["z"]

T_inf = float(d["T_inf"])

# Crop to PINN domain
mx = (x >= X_BOUNDS[0]) & (x <= X_BOUNDS[1])
my = (y >= Y_BOUNDS[0]) & (y <= Y_BOUNDS[1])
mz = (z >= Z_BOUNDS[0]) & (z <= Z_BOUNDS[1])

sl = np.ix_(mx, my, mz)

x = x[mx]
y = y[my]
z = z[mz]

T = d["TEMPERATURE"][sl] + 273.15
W = d["W_VELOCITY"][sl]

X, Y = np.meshgrid(x, y, indexing="ij")

T_center = []
W_center = []
T_width = []
W_width = []
XC = []
YC = []

for k in range(len(z)):

    Tk = T[:, :, k]
    Wk = W[:, :, k]

    # Positive temperature excess
    DT = np.maximum(Tk - T_inf, 0.0)

    # Use warm plume core to estimate thermal center
    weights = np.where(DT > 20.0, DT**2, 0.0)

    xc = np.sum(X * weights) / max(
        np.sum(weights), 1e-12
    )
    yc = np.sum(Y * weights) / max(
        np.sum(weights), 1e-12
    )

    XC.append(xc)
    YC.append(yc)

    r2 = (X - xc)**2 + (Y - yc)**2

    # Average properties close to plume center
    core = r2 <= 0.25**2

    T_center.append(np.mean(Tk[core]))
    W_center.append(np.mean(Wk[core]))

    # Temperature-weighted radial RMS width
    wt = np.where(DT > 20.0, DT, 0.0)

    bt = np.sqrt(
        np.sum(r2 * wt)
        / max(np.sum(wt), 1e-12)
    )

    # Velocity-weighted radial RMS width
    ww = np.where(DT > 20.0, np.maximum(Wk, 0), 0.0)

    bw = np.sqrt(
        np.sum(r2 * ww)
        / max(np.sum(ww), 1e-12)
    )

    T_width.append(bt)
    W_width.append(bw)

T_center = np.asarray(T_center)
W_center = np.asarray(W_center)
T_width = np.asarray(T_width)
W_width = np.asarray(W_width)

XC = np.asarray(XC)
YC = np.asarray(YC)

DT_center = T_center - T_inf

# Reference values near drone altitude
i_ref = np.argmin(np.abs(z - 10.0))
z_ref = z[i_ref]

# Initial similarity comparison:
# assume virtual origin z0 = 0 m
# and normalize at the drone altitude

T_similarity = DT_center[i_ref] * (
    z / z_ref
)**(-5.0 / 3.0)

W_similarity = W_center[i_ref] * (
    z / z_ref
)**(-1.0 / 3.0)

bT_similarity = T_width[i_ref] * z / z_ref
bW_similarity = W_width[i_ref] * z / z_ref

print("\n=== PLUME DEVELOPMENT DIAGNOSTIC ===")
print(f"Ambient temperature: {T_inf:.2f} K")
print(f"Reference altitude: {z_ref:.2f} m")

print(
    "\n z [m] | T_center [K] | dT [K] | "
    "W [m/s] | b_T [m] | b_W [m]"
)

print("-" * 75)

for target_z in np.linspace(8.0, 12.0, 9):

    i = np.argmin(np.abs(z - target_z))

    print(
        f"{z[i]:6.2f} | "
        f"{T_center[i]:12.2f} | "
        f"{DT_center[i]:7.2f} | "
        f"{W_center[i]:7.3f} | "
        f"{T_width[i]:7.3f} | "
        f"{W_width[i]:7.3f}"
    )

print("\n=== SIMILARITY COMPARISON (z0 = 0) ===")

for name, actual, predicted in [
    ("Temperature excess", DT_center, T_similarity),
    ("Vertical velocity", W_center, W_similarity),
    ("Thermal width", T_width, bT_similarity),
    ("Velocity width", W_width, bW_similarity),
]:

    rmse = np.sqrt(np.mean((actual - predicted)**2))

    nrmse = 100 * rmse / max(
        np.mean(np.abs(actual)), 1e-12
    )

    print(
        f"{name:22s}: "
        f"RMSE = {rmse:.4f}, "
        f"NRMSE = {nrmse:.2f}%"
    )

# Plot results
fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 8),
    constrained_layout=True
)

axes[0, 0].plot(z, DT_center, "k-", label="FDS")
axes[0, 0].plot(
    z, T_similarity, "r--", label="Similarity"
)
axes[0, 0].set_title("Centerline temperature excess")
axes[0, 0].set_ylabel("Temperature excess [K]")

axes[0, 1].plot(z, W_center, "k-", label="FDS")
axes[0, 1].plot(
    z, W_similarity, "r--", label="Similarity"
)
axes[0, 1].set_title("Centerline vertical velocity")
axes[0, 1].set_ylabel("Velocity [m/s]")

axes[0, 2].plot(z, T_width, "k-", label="FDS")
axes[0, 2].plot(
    z, bT_similarity, "r--", label="Similarity"
)
axes[0, 2].set_title("Thermal plume width")
axes[0, 2].set_ylabel("RMS width [m]")

axes[1, 0].plot(z, W_width, "k-", label="FDS")
axes[1, 0].plot(
    z, bW_similarity, "r--", label="Similarity"
)
axes[1, 0].set_title("Velocity plume width")
axes[1, 0].set_ylabel("RMS width [m]")

axes[1, 1].plot(z, XC, label="X center")
axes[1, 1].plot(z, YC, label="Y center")
axes[1, 1].set_title("Plume center displacement")
axes[1, 1].set_ylabel("Position [m]")

axes[1, 2].plot(
    z, DT_center / DT_center[i_ref],
    label="Temperature excess"
)
axes[1, 2].plot(
    z, W_center / W_center[i_ref],
    label="Vertical velocity"
)
axes[1, 2].plot(
    z, T_width / T_width[i_ref],
    label="Thermal width"
)
axes[1, 2].set_title("Normalized plume development")
axes[1, 2].set_ylabel("Normalized quantity")

for ax in axes.flat:

    ax.axvline(
        z_ref, color="cyan",
        linestyle=":", label="Drone altitude"
    )

    ax.set_xlabel("Altitude [m]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

out_path = DATA_PATH.parent / "plume_development_diagnostic.png"

fig.savefig(out_path, dpi=150)

print(f"\nSaved diagnostic plot to:\n{out_path}")
print("\n=== DIAGNOSTIC COMPLETE ===")
