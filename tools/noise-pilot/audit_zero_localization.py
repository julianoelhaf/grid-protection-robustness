"""Evaluate the zero-reference counterfactual for localization on fold one."""
import argparse
import json
from pathlib import Path
import zipfile
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from grid_protection_stress.noise_pilot import LABEL_SHA, digest, trusted_ledger
from grid_protection_stress.noise_pilot_data import load_episode, windows_for_episode
from grid_protection_stress.noise_study_runner import condition_spec, verify

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', type=Path, required=True)
p.add_argument('--ledger', type=Path, required=True)
p.add_argument('--run', type=Path, required=True)
p.add_argument('--wheel', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
if a.out.exists():
    raise ValueError('output already exists')
manifest = verify(a.run, wheel=a.wheel, required=('labels.npz',))
if manifest['fold'] != 1:
    raise ValueError('expected fold one')
ledger = trusted_ledger(a.ledger)
label_path = a.data / 'hv_double_line_90kv_labels.csv'
if digest(label_path) != LABEL_SHA:
    raise ValueError('label mismatch')
labels = pd.read_csv(label_path).set_index('sample_id')
fit = a.run / 'fits/fl-clean-42'
receipt = json.loads((fit / 'receipt.json').read_text())
if receipt['model_sha256'] != digest(fit / 'model.joblib') or receipt['manifest_sha256'] != digest(a.run / 'manifest.json'):
    raise ValueError('fit receipt mismatch')
scaler, model = joblib.load(fit / 'model.joblib')
comparisons = {}
for kind in ('white', 'power_law'):
    d = a.run / 'evaluations' / f'fl-clean-42-{kind}-10db-r0'
    rec = json.loads((d / 'receipt.json').read_text())
    if rec['predictions_sha256'] != digest(d / 'predictions.npz') or rec['model_sha256'] != receipt['model_sha256']:
        raise ValueError('prediction receipt mismatch')
    with np.load(d / 'predictions.npz', allow_pickle=False) as x:
        comparisons[kind] = {'ids': x['episode_id'].copy(), 'window': x['window'].copy(),
                             'target': x['target'].copy(), 'baseline': x['prediction'].copy(), 'counter': []}
archive_path = a.data / 'hv_double_line_90kv_preprocessed_data.zip'
archive_hash = digest(archive_path)
with zipfile.ZipFile(archive_path) as archive:
    for i, row in enumerate(r for r in ledger if int(r['fold']) == 1):
        sample = int(row['episode_id'])
        label = labels.loc[sample]
        frame = load_episode(archive, sample, row['waveform_sha256'])
        clean, _, location, mask, _ = windows_for_episode(frame, label, sample)
        for kind, comp in comparisons.items():
            spec = condition_spec(kind, 10, fold=1, realization=0, stream='test')
            noisy, _, loc2, mask2, info = windows_for_episode(frame, label, sample, condition=spec, stream='test')
            positions = np.flatnonzero(mask)
            indices = np.flatnonzero(comp['ids'] == sample)
            if not (np.array_equal(loc2, location) and np.array_equal(mask2, mask) and
                    np.array_equal(comp['window'][indices], positions) and
                    np.array_equal(comp['target'][indices], location[positions])):
                raise ValueError('test pairing mismatch')
            base = model.predict(scaler.transform(noisy[positions].reshape(len(positions), -1)))
            if not np.allclose(base, comp['baseline'][indices], rtol=0, atol=1e-10):
                raise ValueError('saved prediction does not match reconstructed noise')
            noisy[:, :, info['substituted_channels']] = clean[:, :, info['substituted_channels']]
            pred = model.predict(scaler.transform(noisy[positions].reshape(len(positions), -1)))
            comp['counter'].append((indices, pred))
        if (i + 1) % 500 == 0:
            print(f'audited {i+1} test episodes', flush=True)
result = {}
for kind, comp in comparisons.items():
    pred = np.empty_like(comp['baseline'])
    for indices, values in comp['counter']:
        pred[indices] = values
    delta = np.abs(pred - comp['baseline'])
    result[kind] = {'baseline_mae': float(mean_absolute_error(comp['target'], comp['baseline'])),
                    'counterfactual_mae': float(mean_absolute_error(comp['target'], pred)),
                    'changed_windows_gt_1e-6': int((delta > 1e-6).sum()),
                    'changed_episodes_gt_1e-6': int(len(np.unique(comp['ids'][delta > 1e-6]))),
                    'median_abs_prediction_change': float(np.median(delta)),
                    'max_abs_prediction_change': float(np.max(delta)), 'windows': len(pred)}
if digest(archive_path) != archive_hash or digest(label_path) != LABEL_SHA:
    raise ValueError('source changed during audit')
trusted_ledger(a.ledger)
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
print(json.dumps(result, indent=2, allow_nan=False))
