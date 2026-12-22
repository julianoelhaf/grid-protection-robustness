import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from grid_protection_stress.noise_pilot import CONDITIONS, digest


def test_render_report_recomputes_metrics(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    items = []
    for task in ("fc", "fl"):
        for condition in CONDITIONS:
            folder = run / "evaluations" / f"{task}-{condition}"
            folder.mkdir(parents=True)
            target = np.array([0, 1])
            arrays = {"target": target, "ids": np.array([4, 5]), "clean": target.copy()}
            if condition != "clean":
                arrays[condition] = target.copy()
            np.savez(folder / "predictions.npz", **arrays)
            value = 1.0 if task == "fc" else 0.0
            metrics = {"clean": value}
            if condition != "clean":
                metrics[condition] = value
            (folder / "receipt.json").write_text(json.dumps({"predictions_sha256": digest(folder / "predictions.npz"), "metrics": metrics}))
            items.append({"task": task, "condition": condition})
    (run / "pilot-summary.json").write_text(json.dumps({"fold": 1, "test_realizations": 1, "results": items}))
    script = Path(__file__).resolve().parents[2] / "tools/noise-pilot/render_report.py"
    out = tmp_path / "report"
    subprocess.run([sys.executable, str(script), "--run", str(run), "--out", str(out)], check=True)
    assert (out / "pilot-results.csv").exists()
    assert (out / "pilot-results.svg").exists()
    assert "one test-noise realization" in (out / "README.md").read_text()
