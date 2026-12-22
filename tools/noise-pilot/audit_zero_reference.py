"""Audit zero-reference channels and their relation to PROTECT-90 topology.

Read authenticated source episodes; compare saved test predictions with an
exploratory counterfactual that removes only noise on zero-reference channels.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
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
    raise ValueError('expected completed fold-one rehearsal')
ledger = trusted_ledger(a.ledger)
label_file = a.data / 'hv_double_line_90kv_labels.csv'
if digest(label_file) != LABEL_SHA:
    raise ValueError('label mismatch')
labels = pd.read_csv(label_file).set_index('sample_id')
with np.load(a.run / 'labels.npz', allow_pickle=False) as arr:
    splits = {int(i): str(s) for i, s in zip(arr['ids'], arr['split'])}
fit = a.run / 'fits/fc-clean-42'
receipt = json.loads((fit / 'receipt.json').read_text())
if receipt['model_sha256'] != digest(fit / 'model.joblib') or receipt['manifest_sha256'] != digest(a.run / 'manifest.json'):
    raise ValueError('fit receipt mismatch')
scaler, model = joblib.load(fit / 'model.joblib')
comparisons = {}
for kind in ('white', 'power_law'):
    d = a.run / 'evaluations' / f'fc-clean-42-{kind}-10db-r0'
    rec = json.loads((d / 'receipt.json').read_text())
    if rec['predictions_sha256'] != digest(d / 'predictions.npz') or rec['model_sha256'] != receipt['model_sha256']:
        raise ValueError('prediction receipt mismatch')
    with np.load(d / 'predictions.npz', allow_pickle=False) as x:
        comparisons[kind] = {'ids': x['episode_id'].copy(), 'window': x['window'].copy(),
                             'target': x['target'].copy(), 'baseline': x['prediction'].copy(), 'counter': []}
archive_path = a.data / 'hv_double_line_90kv_preprocessed_data.zip'
archive_hash = digest(archive_path)
counts = Counter()
channel_counts = Counter()
topology_counts = Counter()
floors = defaultdict(list)
episodes = []
channels = []
columns = None
with zipfile.ZipFile(archive_path) as archive:
    for i, row in enumerate(ledger):
        sample = int(row['episode_id'])
        split = splits[sample]
        label = labels.loc[sample]
        frame = load_episode(archive, sample, row['waveform_sha256'])
        if columns is None:
            columns = list(frame.columns[1:])
        elif list(frame.columns[1:]) != columns:
            raise ValueError('channel order changed')
        t = frame['time_s'].to_numpy(dtype=np.float64)
        x = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
        onset = float(label['t_evnt_start'])
        ref = (t >= onset - .081) & (t < onset - .031)
        rms = np.sqrt(np.mean(x[ref] ** 2, axis=0))
        zero = rms == 0
        nz = np.flatnonzero(zero)
        full_nonzero = np.any(x != 0, axis=0)
        status12, status23 = bool(label['line_1_2_b_on']), bool(label['line_2_3_b_on'])
        counts['episodes'] += 1
        counts[f'episodes_{split}'] += 1
        counts[f'zero_channels_{split}'] += len(nz)
        if len(nz):
            counts['episodes_with_zero'] += 1
            counts[f'episodes_with_zero_{split}'] += 1
        episode = {'sample_id': sample, 'split': split, 'line_1_2_b_on': status12,
                   'line_2_3_b_on': status23, 'zero_channels': len(nz)}
        episodes.append(episode)
        for idx in nz:
            name = columns[idx]
            quantity = 'current' if idx % 6 < 3 else 'voltage'
            group = np.arange(48)[np.arange(48) % 6 < 3] if quantity == 'current' else np.arange(48)[np.arange(48) % 6 >= 3]
            nonzero = rms[group][rms[group] > 0]
            floor = float(np.median(nonzero))
            if 'Line_01_02B' in name:
                line, state = '1_2_b', 'on' if status12 else 'off'
            elif 'Line_02_03B' in name:
                line, state = '2_3_b', 'on' if status23 else 'off'
            else:
                line, state = 'other', 'not_b'
            counts['zero_channels'] += 1
            channel_counts[name] += 1
            topology_counts[f'{line}:{state}:{quantity}'] += 1
            counts['zero_reference_nonzero_elsewhere'] += int(full_nonzero[idx])
            floors[quantity].append(floor)
            channels.append({'sample_id': sample, 'split': split, 'channel': name, 'line': line,
                             'topology': state, 'quantity': quantity, 'floor_rms': floor,
                             'nonzero_elsewhere': bool(full_nonzero[idx])})
        if split == 'test':
            for kind, comp in comparisons.items():
                spec = condition_spec(kind, 10, fold=1, realization=0, stream='test')
                noisy, cls, _, _, info = windows_for_episode(frame, label, sample, condition=spec, stream='test')
                if list(nz) != info['substituted_channels']:
                    raise ValueError('fallback channel mismatch')
                baseline_idx = np.flatnonzero(comp["ids"] == sample)
                replayed = model.predict(scaler.transform(noisy.reshape(len(noisy), -1)))
                if not np.array_equal(replayed, comp["baseline"][baseline_idx]):
                    raise ValueError(f"saved prediction does not match reconstructed noise: {kind} {sample}")
                clean, _, _, _, _ = windows_for_episode(frame, label, sample)
                noisy[:, :, nz] = clean[:, :, nz]
                pred = model.predict(scaler.transform(noisy.reshape(len(noisy), -1)))
                indices = np.flatnonzero(comp['ids'] == sample)
                if not (len(indices) == len(pred) and np.array_equal(comp['window'][indices], np.arange(len(pred)))
                        and np.array_equal(comp['target'][indices], cls)):
                    raise ValueError('test pairing mismatch')
                comp['counter'].append((indices, pred))
        if (i + 1) % 500 == 0:
            print(f'audited {i+1}/{len(ledger)}', flush=True)
if counts['zero_channels'] != manifest['substitution_counts']['white']:
    raise ValueError('substitution total differs from preparation')
results = {}
for kind, comp in comparisons.items():
    pred = np.empty_like(comp['baseline'])
    for indices, values in comp['counter']:
        pred[indices] = values
    baseline = comp['baseline']
    target = comp['target']
    changed = pred != baseline
    affected_ids = {row['sample_id'] for row in episodes if row['zero_channels'] and row['split'] == 'test'}
    results[kind] = {'baseline_f1': float(f1_score(target, baseline, average='macro', zero_division=0)),
        'counterfactual_f1': float(f1_score(target, pred, average='macro', zero_division=0)),
        'changed_windows': int(changed.sum()), 'changed_episodes': int(len(np.unique(comp['ids'][changed]))),
        'baseline_correct_counter_wrong': int(((baseline == target) & (pred != target)).sum()),
        'baseline_wrong_counter_correct': int(((baseline != target) & (pred == target)).sum()),
        'affected_test_episodes': len(affected_ids), 'test_windows': len(target)}
summary = {'counts': dict(counts), 'topology_counts': dict(topology_counts), 'channel_counts': dict(channel_counts),
           'floor_rms_quantiles': {k: dict(zip(('min','p25','median','p75','max'),
                  np.quantile(v, [0,.25,.5,.75,1]).tolist())) for k,v in floors.items()},
           'counterfactual_10db_realization0': results,
           'archive_sha256': archive_hash, 'manifest_sha256': digest(a.run / 'manifest.json')}
if digest(archive_path) != archive_hash or digest(label_file) != LABEL_SHA:
    raise ValueError('source changed during audit')
trusted_ledger(a.ledger)
a.out.mkdir(parents=True)
for name, records in (('episodes.csv', episodes), ('zero_channels.csv', channels)):
    with (a.out / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys()); writer.writeheader(); writer.writerows(records)
(a.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
