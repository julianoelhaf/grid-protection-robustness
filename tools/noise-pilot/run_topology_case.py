"""Run one explicitly indexed case in a single-fold, single-seed rehearsal."""

import argparse
import json
from pathlib import Path

from grid_protection_stress.noise_study_design import bounded_topology_evaluations
from grid_protection_stress.noise_study_runner import evaluate

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--run", type=Path, required=True)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--ledger", type=Path, required=True)
p.add_argument("--wheel", type=Path, required=True)
p.add_argument("--index", type=int, required=True)
a = p.parse_args()
cases = [case for case in bounded_topology_evaluations() if case.fit.fold == 1 and case.fit.model_seed == 42]
if len(cases) != 152 or not 0 <= a.index < len(cases):
    raise ValueError("invalid rehearsal case index")
case = cases[a.index]
metric = evaluate(a.run, a.data, a.ledger, task=case.fit.task,
                  train_condition=case.fit.train_condition, model_seed=case.fit.model_seed,
                  condition=case.condition, level=case.snr_db, realization=case.realization, wheel=a.wheel)
print(json.dumps({"index": a.index, "metric": metric}, allow_nan=False))
