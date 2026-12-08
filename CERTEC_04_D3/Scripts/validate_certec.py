import pandas as pd
import matplotlib.pyplot as plt

# 1. Load Real-World Data (row 0 = header, row 1 = units -> skip row 1)
exp_tc = pd.read_csv("Real-World Data/CERTEC_04_D3.csv", skiprows=[1])
exp_rad = pd.read_csv("Real-World Data/CERTEC_04_D3_rad.csv", skiprows=[1])

# Use positional indexing so column header names don't break the script
exp_z, exp_T = exp_tc.iloc[:, 0], exp_tc.iloc[:, 1]
exp_t, exp_hf, exp_lf = exp_rad.iloc[:, 0], exp_rad.iloc[:, 1], exp_rad.iloc[:, 2]

# 2. Load NIST Reference FDS Data (row 0 = units, row 1 = header)
nist_line = pd.read_csv("Simulated Data from NIST/CERTEC_04_D3_line.csv", skiprows=1)
nist_devc = pd.read_csv("Simulated Data from NIST/CERTEC_04_D3_devc.csv", skiprows=1)

# 3. Load Your FDS Data
my_line = pd.read_csv("CERTEC_04_D3_line.csv", skiprows=1)
my_devc = pd.read_csv("CERTEC_04_D3_devc.csv", skiprows=1)

# 4. Steady-State Averages (20s to 60s)
t_start, t_end = 20, 60
my_ss = my_devc[(my_devc["Time"] >= t_start) & (my_devc["Time"] <= t_end)]
nist_ss = nist_devc[(nist_devc["Time"] >= t_start) & (nist_devc["Time"] <= t_end)]

def rel_err(model, ref):
    return ((model - ref) / ref) * 100

print("=== STEADY-STATE VALIDATION (20s - 60s) ===")
print(f"{'Metric':<20} {'My FDS':>10} {'NIST FDS':>10} {'Real-World':>12} {'Err vs NIST':>13} {'Err vs Exp':>12}")
print("-" * 82)

metrics = [
    ("Heat Flux (kW/m2)", my_ss["HF_wide"].mean(), nist_ss["HF_wide"].mean(), exp_hf.mean()),
    ("Flame Height (m)",  my_ss["L_F"].mean(),     nist_ss["L_F"].mean(),     exp_lf.mean()),
]

for name, m, n, e in metrics:
    print(f"{name:<20} {m:>10.2f} {n:>10.2f} {e:>12.2f} {rel_err(m, n):>12.1f}% {rel_err(m, e):>11.1f}%")

# 5. Plot All 3 Comparisons
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Plot 1: Centerline Temperature Profile
axes[0].plot(exp_T, exp_z, "ko", label="Real-World (CERTEC)")
axes[0].plot(nist_line["TC"], nist_line["z_TC"], "b--", label="NIST FDS")
axes[0].plot(my_line["TC"], my_line["z_TC"], "r-", linewidth=1.5, label="My FDS")
axes[0].set_xlabel("Temperature (°C)")
axes[0].set_ylabel("Height z (m)")
axes[0].set_title("Centerline Temperature")
axes[0].legend()
axes[0].grid(True)

# Plot 2: Radiant Heat Flux
axes[1].plot(exp_t, exp_hf, "ko-", label="Real-World (CERTEC)")
axes[1].plot(nist_devc["Time"], nist_devc["HF_wide"], "b--", alpha=0.7, label="NIST FDS")
axes[1].plot(my_devc["Time"], my_devc["HF_wide"], "r-", alpha=0.8, label="My FDS")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Radiant Heat Flux (kW/m²)")
axes[1].set_title("Radiant Heat Flux (HF_wide)")
axes[1].legend()
axes[1].grid(True)

# Plot 3: Flame Height
axes[2].plot(exp_t, exp_lf, "ko-", label="Real-World (CERTEC)")
axes[2].plot(nist_devc["Time"], nist_devc["L_F"], "b--", alpha=0.7, label="NIST FDS")
axes[2].plot(my_devc["Time"], my_devc["L_F"], "r-", alpha=0.8, label="My FDS")
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Flame Height (m)")
axes[2].set_title("Flame Height (L_F)")
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.savefig("CERTEC_04_D3_validation.png", dpi=300)
plt.show()