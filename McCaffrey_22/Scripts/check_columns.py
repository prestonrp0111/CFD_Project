import glob
import pandas as pd


def find_csv(pattern):
  matches = glob.glob(pattern)
  return matches[0] if matches else None


files = {
    "Real World": find_csv("Real World Data/*.csv"),
    "NIST Line": find_csv("NIST Simulation Data/*_line.csv"),
    "My FDS Line": find_csv("Simulation Data/*_line.csv"),
}

for label, path in files.items():
  print(f"=== {label} ({path}) ===")
  if not path:
    print("ERROR: File not found\n")
    continue
  try:
    df = pd.read_csv(path, header=None, nrows=4)
    print(df, "\n")
  except Exception as e:
    print(f"ERROR: {e}\n")