"""Exercise the full pipeline on a tiny real-data subset; not pilot results."""
import argparse
from pathlib import Path
from grid_protection_stress.noise_pilot import prepare, fit, evaluate, CONDITIONS

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, required=True)
p.add_argument("--folds", type=Path, required=True)
p.add_argument("--run", type=Path, required=True)
p.add_argument("--wheel", type=Path, required=True)
a = p.parse_args()
prepare(a.data, a.folds, a.run, wheel_path=a.wheel, subset=[0, 1, 2, 3, 4, 1710, 5309])
for task in ("fc", "fl"):
    for condition in CONDITIONS:
        fit(a.run, task, condition, wheel_path=a.wheel, max_epochs=2, patience=1, hidden_layers=[4])
    for condition in CONDITIONS:
        evaluate(a.run, task, condition, wheel_path=a.wheel)
print("REAL-DATA SUBSET SMOKE PASS; NOT FULL-FOLD RESULTS", flush=True)
