
from pathlib import Path
import numpy as np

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
rho_inf = float(d["rho_inf"])
u_amb = float(d["u_amb"])

# Crop to the PINN domain
mx = (x >= X_BOUNDS[0]) & (x <= X_BOUNDS[1])
my = (y >= Y_BOUNDS[0]) & (y <= Y_BOUNDS[1])
mz = (z >= Z_BOUNDS[0]) & (z <= Z_BOUNDS[1])

sl = np.ix_(mx, my, mz)

x = x[mx]
y = y[my]
z = z[mz]

T = d["TEMPERATURE"][sl] + 273.15
P = d["PRESSURE"][sl]

U = d["U_VELOCITY"][sl]
V = d["V_VELOCITY"][sl]
W = d["W_VELOCITY"][sl]

print("\n=== AMBIENT CONDITIONS ===")
print(f"Temperature: {T_inf:.2f} K")
print(f"Density:     {rho_inf:.4f} kg/m^3")
print(f"Wind speed:  {u_amb:.3f} m/s")

print("\n=== COMPUTATIONAL DOMAIN ===")
print(f"X: {x.min():.2f} to {x.max():.2f} m")
print(f"Y: {y.min():.2f} to {y.max():.2f} m")
print(f"Z: {z.min():.2f} to {z.max():.2f} m")


def analyze_boundary(name, t, p, u, v, w, vn):

    dt = t - T_inf

    print(f"\n=== {name} ===")

    print("\nTemperature:")
    print(f"  Mean:            {np.mean(t):.3f} K")
    print(f"  Min:             {np.min(t):.3f} K")
    print(f"  Max:             {np.max(t):.3f} K")
    print(f"  Mean excess:     {np.mean(dt):.3f} K")
    print(f"  RMSE vs ambient: {np.sqrt(np.mean(dt**2)):.3f} K")
    print(f"  95th pct |dT|:   {np.percentile(np.abs(dt), 95):.3f} K")
    print(f"  Points > 5 K:    {100*np.mean(dt > 5):.2f}%")
    print(f"  Points > 20 K:   {100*np.mean(dt > 20):.2f}%")

    print("\nPressure:")
    print(f"  Mean:            {np.mean(p):.5f} Pa")
    print(f"  Min:             {np.min(p):.5f} Pa")
    print(f"  Max:             {np.max(p):.5f} Pa")
    print(f"  RMS:             {np.sqrt(np.mean(p**2)):.5f} Pa")

    print("\nVelocity:")
    print(f"  Mean U:          {np.mean(u):.4f} m/s")
    print(f"  Mean V:          {np.mean(v):.4f} m/s")
    print(f"  Mean W:          {np.mean(w):.4f} m/s")

    print("\nNormal velocity (positive = outflow):")
    print(f"  Mean:            {np.mean(vn):.4f} m/s")
    print(f"  Min:             {np.min(vn):.4f} m/s")
    print(f"  Max:             {np.max(vn):.4f} m/s")
    print(f"  Inflow points:   {100*np.mean(vn < 0):.2f}%")
    print(f"  Outflow points:  {100*np.mean(vn > 0):.2f}%")


# Negative X boundary
analyze_boundary(
    "NEGATIVE X BOUNDARY",
    T[0, :, :],
    P[0, :, :],
    U[0, :, :],
    V[0, :, :],
    W[0, :, :],
    -U[0, :, :]
)

# Positive X boundary
analyze_boundary(
    "POSITIVE X BOUNDARY",
    T[-1, :, :],
    P[-1, :, :],
    U[-1, :, :],
    V[-1, :, :],
    W[-1, :, :],
    U[-1, :, :]
)

# Negative Y boundary
analyze_boundary(
    "NEGATIVE Y BOUNDARY",
    T[:, 0, :],
    P[:, 0, :],
    U[:, 0, :],
    V[:, 0, :],
    W[:, 0, :],
    -V[:, 0, :]
)

# Positive Y boundary
analyze_boundary(
    "POSITIVE Y BOUNDARY",
    T[:, -1, :],
    P[:, -1, :],
    U[:, -1, :],
    V[:, -1, :],
    W[:, -1, :],
    V[:, -1, :]
)

print("\n=== DIAGNOSTIC COMPLETE ===")
