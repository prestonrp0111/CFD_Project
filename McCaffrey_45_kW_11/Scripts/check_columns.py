import pandas as pd

files = {
    "Real World": "Real World Data/McCaffrey_45kW.csv",
    "NIST Line":  "NIST Simulation Data/McCaffrey_45_kW_11_line.csv",
    "My FDS Line": "Simulation Data/McCaffrey_45_kW_11_line.csv",
}

for label, path in files.items():
    print(f"=== {label} ===")
    try:
        # Read raw first 3 rows so we can see headers and units
        df = pd.read_csv(path, header=None, nrows=4)
        print(df, "\n")
    except Exception as e:
        print(f"ERROR: {e}\n")
    