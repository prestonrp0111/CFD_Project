import pandas as pd

files = {
    "Real-World (rad)": "Real-World Data/CERTEC_04_D3_rad.csv",
    "Real-World (main)": "Real-World Data/CERTEC_04_D3.csv",
    "NIST Line": "Simulated Data from NIST/CERTEC_04_D3_line.csv",
    "My FDS Line": "CERTEC_04_D3_line.csv",
    "NIST Devc": "Simulated Data from NIST/CERTEC_04_D3_devc.csv",
    "My FDS Devc": "CERTEC_04_D3_devc.csv",
}

for label, path in files.items():
    try:
        # FDS CSVs have units on row 0 and headers on row 1
        df = pd.read_csv(path, skiprows=1, nrows=3)
        print(f"=== {label} ===")
        print(list(df.columns))
        print(df.head(2), "\n")
    except Exception as e:
        print(f"=== {label} === ERROR: {e}\n")