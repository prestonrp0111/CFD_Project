from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent

files = {
    "McCaffrey 22 kW": ROOT / "McCaffrey_22/Real World Data/McCaffrey_22kW.csv",
    "McCaffrey 45 kW": (
        ROOT / "McCaffrey_45_kW_11/Real World Data/McCaffrey_45kW.csv"
    ),
}

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)

for ax, (title, path) in zip(axes, files.items()):
  if not path.exists():
    ax.set_title(f"{title} (File not found)")
    continue

  df = pd.read_csv(path)
  df.columns = df.columns.str.strip()
  df["X"] = pd.to_numeric(df["X"], errors="coerce")
  df["Z"] = pd.to_numeric(df["Z"], errors="coerce")
  df = df.dropna(subset=["X", "Z"])

  is_centerline = df["X"].abs() < 1e-3
  contour_pts = df[~is_centerline]
  centerline_pts = df[is_centerline]

  # Off-centerline digitized contour points
  ax.scatter(
      contour_pts["X"],
      contour_pts["Z"],
      color="steelblue",
      s=12,
      alpha=0.55,
      label=f"Digitized Contour Points (n={len(contour_pts)})",
  )

  # Centerline (X = 0) points
  ax.scatter(
      centerline_pts["X"],
      centerline_pts["Z"],
      color="crimson",
      edgecolors="black",
      linewidths=0.5,
      s=45,
      zorder=5,
      label=f"Centerline X=0 Points (n={len(centerline_pts)})",
  )

  # Burner half-width (0.3 m burner -> 0 to 0.15 m)
  ax.plot(
      [0.0, 0.15],
      [0.0, 0.0],
      color="darkorange",
      lw=5,
      solid_capstyle="butt",
      label="Burner Half-Width (0.15 m)",
  )

  ax.set_title(f"{title} — Contour vs. Centerline Points")
  ax.set_xlabel("Radial Distance X (m)")
  ax.set_ylabel("Height Z (m)")
  ax.set_ylim(bottom=-0.05)
  ax.grid(True, alpha=0.3)
  ax.legend(loc="upper right", fontsize=8.5)

out_png = ROOT / "McCaffrey_measurement_locations.png"
plt.savefig(out_png, dpi=200)
print(f"Saved plot to {out_png}")
plt.show()