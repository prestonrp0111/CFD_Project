from pathlib import Path
import os
import sys
import subprocess
import re
import csv
import statistics

SEEDS = [42, 43, 44, 45, 46]
SCRIPT = Path(__file__).resolve().with_name('train_steady_pinn.py')
RESULTS = SCRIPT.parent / 'seed_study_results'
RESULTS.mkdir(exist_ok=True)

if not SCRIPT.is_file():
    raise FileNotFoundError(SCRIPT)

rows = []
for seed in SEEDS:
    print(f'\n=== Running seed {seed} ===', flush=True)
    env = os.environ.copy()
    env['PINN_SEED'] = str(seed)
    log_path = RESULTS / f'seed_{seed}.txt'
    with log_path.open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(
            [sys.executable, '-u', str(SCRIPT)],
            cwd=SCRIPT.parent, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', bufsize=1,
        )
        for line in proc.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        status = proc.wait()
    if status != 0:
        raise SystemExit(f'Seed {seed} failed (exit {status}). See {log_path}')
    output = log_path.read_text(encoding='utf-8')
    row = {'seed': seed}
    for name, label in [('u_rmse_m_s','U-vel'), ('v_rmse_m_s','V-vel'), ('w_rmse_m_s','W-vel'), ('temperature_rmse_K','Temp')]:
        m = re.search(rf'{label}\s*\| All RMSE:\s*([\d.]+).*?Core \(dT>20K\) RMSE:\s*([\d.]+)', output)
        if m:
            row[name] = float(m[1])
            row['core_' + name] = float(m[2])
    m = re.search(r'PINN Inferred Total HRR\s*:\s*([\d.]+) kW.*?err\s*=\s*([+-]?[\d.]+)%', output)
    if m:
        row['hrr_kW'] = float(m[1])
        row['hrr_error_pct'] = float(m[2])
        row['absolute_hrr_error_pct'] = abs(float(m[2]))
    if len(row) != 12:
        print(f'Warning: some metrics could not be parsed for seed {seed}; see the log.')
    rows.append(row)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (RESULTS / 'seed_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Completed seed {seed}. Log: {log_path}', flush=True)

print('\n=== Five-seed summary (mean +/- sample standard deviation) ===')
for key in columns:
    if key == 'seed':
        continue
    values = [r[key] for r in rows if key in r]
    if len(values) == len(SEEDS):
        print(f'{key}: {statistics.mean(values):.4f} +/- {statistics.stdev(values):.4f}')
    else:
        print(f'{key}: incomplete ({len(values)}/{len(SEEDS)} runs)')
print(f'\nCSV and logs: {RESULTS}')
