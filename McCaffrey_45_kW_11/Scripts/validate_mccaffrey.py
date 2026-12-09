import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load FDS Line Data (row 0 = units, row 1 = headers -> skiprows=1)
nist = pd.read_csv("NIST Simulation Data/McCaffrey_45_kW_11_line.csv", skiprows=1)
my_fds = pd.read_csv("Simulation Data/McCaffrey_45_kW_11_line.csv", skiprows=1)

# 2. Load Real-World Data (header on row 0, no units row)
exp = pd.read_csv("Real World Data/McCaffrey_45kW.csv")

# Extract centerline points (smallest |X| for each temperature contour)
exp["abs_X"] = exp["X"].abs()
exp_center = exp.loc[exp.groupby("T")["abs_X"].idxmin()].sort_values("Z")

# 3. Print Verification Metrics (My FDS vs NIST FDS)
def mean_rel_err(m, ref):
    return np.mean(np.abs(m - ref) / np.maximum(np.abs(ref), 1e-6)) * 100

print("=== VERIFICATION: MY FDS vs. NIST FDS ===")
print(f"Temperature (tmp)  Mean Abs Rel Diff: {mean_rel_err(my_fds['tmp'], nist['tmp']):.2f}%")
print(f"Velocity (w-vel)   Mean Abs Rel Diff: {mean_rel_err(my_fds['w-vel'], nist['w-vel']):.2f}%")
print(f"Probe (bdp)        Mean Abs Rel Diff: {mean_rel_err(my_fds['bdp'], nist['bdp']):.2f}%")

# 4. Plot Comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Plot 1: Centerline Temperature
axes[0].plot(nist["tmp"], nist["Height"], "b--", linewidth=2, label="NIST FDS")
axes[0].plot(my_fds["tmp"], my_fds["Height"], "r-", linewidth=1.5, label="My FDS (8-core)")
axes[0].scatter(exp_center["T"], exp_center["Z"], color="black", zorder=5, label="Real-World (McCaffrey, near X=0)")
axes[0].set_xlabel("Temperature (°C)")
axes[0].set_ylabel("Height (m)")
axes[0].set_title("Centerline Temperature")
axes[0].legend()
axes[0].grid(True)

# Plot 2: Centerline Vertical Velocity
axes[1].plot(nist["w-vel"], nist["Height"], "b--", linewidth=2, label="NIST FDS (w-vel)")
axes[1].plot(my_fds["w-vel"], my_fds["Height"], "r-", linewidth=1.5, label="My FDS (w-vel)")
axes[1].plot(nist["bdp"], nist["Height"], "g:", linewidth=1.5, label="NIST FDS (bdp)")
axes[1].plot(my_fds["bdp"], my_fds["Height"], "m-.", linewidth=1.2, label="My FDS (bdp)")
axes[1].set_xlabel("Velocity (m/s)")
axes[1].set_ylabel("Height (m)")
axes[1].set_title("Centerline Velocity")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("McCaffrey_45_kW_11_validation.png", dpi=300)
plt.show()