import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Load datasets
exp_df = pd.read_csv("Real World Data/McCaffrey_22kW.csv")
nist_df = pd.read_csv(
    "NIST Simulation Data/McCaffrey_22_kW_11_line.csv", header=1
)
fds_df = pd.read_csv("Simulation Data/McCaffrey_22_kW_11_line.csv", header=1)

# Clean column whitespace and ensure numeric types
for df in (exp_df, nist_df, fds_df):
  df.columns = df.columns.str.strip()
  for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Extract centerline points (X == 0) from experimental data
exp_cl = exp_df[exp_df["X"].abs() < 1e-3].sort_values("Z").dropna()

# 2. Compute validation metrics (My FDS vs NIST FDS)
temp_diff = fds_df["tmp"] - nist_df["tmp"]
wvel_diff = fds_df["w-vel"] - nist_df["w-vel"]

print("=== My FDS vs. NIST FDS (Centerline) ===")
print(
    f"Temperature -> MAE: {temp_diff.abs().mean():.2f} °C | RMSE:"
    f" {np.sqrt((temp_diff**2).mean()):.2f} °C | Max Diff:"
    f" {temp_diff.abs().max():.2f} °C"
)
print(
    f"W-Velocity  -> MAE: {wvel_diff.abs().mean():.4f} m/s | RMSE:"
    f" {np.sqrt((wvel_diff**2).mean()):.4f} m/s | Max Diff:"
    f" {wvel_diff.abs().max():.4f} m/s"
)

# Interpolate FDS temperature onto experimental centerline heights
if not exp_cl.empty:
  fds_interp_T = np.interp(exp_cl["Z"], fds_df["Height"], fds_df["tmp"])
  exp_diff = fds_interp_T - exp_cl["T"]
  print("\n=== My FDS vs. Real World (Centerline T) ===")
  print(
      f"Temperature -> MAE: {np.abs(exp_diff).mean():.2f} °C | RMSE:"
      f" {np.sqrt((exp_diff**2).mean()):.2f} °C"
  )

# 3. Plot comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Temperature profile
axes[0].plot(
    nist_df["Height"],
    nist_df["tmp"],
    label="NIST FDS",
    linewidth=2.2,
    linestyle="--",
)
axes[0].plot(
    fds_df["Height"], fds_df["tmp"], label="My FDS", linewidth=1.8, alpha=0.9
)
if not exp_cl.empty:
  axes[0].scatter(
      exp_cl["Z"],
      exp_cl["T"],
      label="Real World (X=0)",
      color="black",
      zorder=5,
      s=30,
  )
axes[0].set_title("McCaffrey 22 kW - Centerline Temperature")
axes[0].set_xlabel("Height, Z (m)")
axes[0].set_ylabel("Temperature (°C)")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

# Vertical velocity profile
axes[1].plot(
    nist_df["Height"],
    nist_df["w-vel"],
    label="NIST FDS",
    linewidth=2.2,
    linestyle="--",
)
axes[1].plot(
    fds_df["Height"], fds_df["w-vel"], label="My FDS", linewidth=1.8, alpha=0.9
)
axes[1].set_title("McCaffrey 22 kW - Centerline Vertical Velocity")
axes[1].set_xlabel("Height, Z (m)")
axes[1].set_ylabel("Vertical Velocity, w-vel (m/s)")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
output_path = "McCaffrey_22_kW_11_validation.png"
plt.savefig(output_path, dpi=300)
print(f"\nSaved plot to {output_path}")
plt.show()