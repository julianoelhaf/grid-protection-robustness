"""Verify the portable DPSP evidence supplement using only NumPy and the standard library."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np


def scores(task, y, prediction):
    assert y.ndim == prediction.ndim == 1 and len(y) == len(prediction)
    assert np.isfinite(y).all() and np.isfinite(prediction).all()
    if task == 'fc':
        classes = np.union1d(y, prediction)
        tp = np.array([np.sum((y == c) & (prediction == c)) for c in classes])
        actual = np.array([np.sum(y == c) for c in classes])
        predicted = np.array([np.sum(prediction == c) for c in classes])
        precision = np.divide(tp, predicted, out=np.zeros(len(classes)), where=predicted != 0)
        recall = np.divide(tp, actual, out=np.zeros(len(classes)), where=actual != 0)
        return {'precision': float(precision.mean()), 'recall': float(recall.mean()),
                'f1_score': float(np.mean(2 * tp / (actual + predicted)))}
    error = y - prediction
    variance = np.sum((y - np.mean(y)) ** 2)
    assert variance > 0
    valid = np.abs(y) > 1e-8
    return {'mae': float(np.mean(np.abs(error))), 'rmse': float(np.sqrt(np.mean(error ** 2))),
            'r2': float(1 - np.sum(error ** 2) / variance),
            'mape': float(np.mean(np.abs(error[valid]) / np.maximum(np.abs(y[valid]), 1e-8)) * 100)}

def verify(root):
    protocol = Path(__file__).with_name("dpsp_protocol")
    if protocol.is_dir():
        for name in ("episode_folds.csv", "TASKS.json", "fit_receipts.json", "reference_scores.csv"):
            if (root / name).read_bytes() != (protocol / name).read_bytes():
                raise ValueError(f"DPSP supplement differs from the pinned {name}")
    def read(name):
        return json.loads((root / name).read_bytes())

    with (root/'episode_folds.csv').open() as stream:
        records = list(csv.DictReader(stream))
    fixed = {int(r['episode_id']): int(r['fold']) for r in records}
    assert len(records) == len(fixed) == 9022 and set(fixed.values()) == set(range(1,6))
    task_rows = read('TASKS.json')
    receipt_rows = read('fit_receipts.json')
    tasks = {r['id']: (r['condition_id'],r['task'],r['fold']) for r in task_rows}
    receipts = {r['id']:r for r in receipt_rows}
    matrix = {(c,t,k) for c in range(29) for t in ('fc','fl') for k in range(1,6)}
    assert len(task_rows) == len(receipt_rows) == len(tasks) == 290
    assert set(tasks.values()) == matrix and receipts.keys() == tasks.keys()
    assert {p.name for p in (root/'predictions').iterdir()} == {f'{i:03d}.npz' for i in tasks}
    primary, truth_by_fold, row_contract = {}, {}, {}
    for i,(condition,task,fold) in sorted(tasks.items()):
        receipt=receipts[i]
        assert (receipt['condition_id'],receipt['task'],receipt['fold']) == (condition,task,fold)
        archive=root/'predictions'/f'{i:03d}.npz'
        with archive.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest() == receipt['prediction_sha256'], i
        with np.load(archive,allow_pickle=False) as a:
            ids, starts, row = (a[k] for k in ('sample_ids','start_time','source_window_row'))
            expected_rows={'fc':207506,'fl':81198}[task]
            assert ids.shape == starts.shape == row.shape == (expected_rows,)
            assert ids.dtype.kind == row.dtype.kind == 'i' and np.isfinite(starts).all()
            assert len(np.unique(row)) == expected_rows
            assert set(ids.tolist()) == set(fixed)
            row_hash=hashlib.sha256(ids.tobytes()+starts.tobytes()+row.tobytes()).digest()
            assert row_contract.setdefault(task,row_hash) == row_hash, i
            groups=np.fromiter((fixed[int(episode)] for episode in ids),dtype=np.uint8,count=len(ids))
            test, train=a['test_idx'],a['train_idx']
            assert np.array_equal(test, np.flatnonzero(groups == fold)), i
            assert np.array_equal(train, np.flatnonzero(groups != fold)), i
            assert len(test) == receipt['n_test'] == len(a['y_true'])
            truth = a['y_true']
            if task=='fc':
                assert np.isin(truth, np.arange(11)).all(), i
            key=(task,fold)
            assert np.array_equal(truth_by_fold.setdefault(key,truth),truth), i
            measured=scores(task,truth,a['y_pred'])
            assert measured.keys() == receipt['metrics'].keys()
            for key,val in measured.items():
                assert math.isclose(val,receipt['metrics'][key],rel_tol=0,abs_tol=1e-10),(i,key)
            primary[condition,task,fold]=measured['f1_score' if task=='fc' else 'mae']

    with (root/'reference_scores.csv').open() as stream:
        reference=list(csv.DictReader(stream))
    assert len(reference) == 58
    assert {(int(r['condition_id']),r['task']) for r in reference} == {(c,t) for c,t,_ in matrix}
    for r in reference:
        c,t=int(r['condition_id']),r['task']
        values=[primary[c,t,k] for k in range(1,6)]
        expected=[float(r[f'fold_{k}']) for k in range(1,6)]
        mean,sd=statistics.mean(values),statistics.pstdev(values)
        baseline=statistics.mean(primary[0,t,k] for k in range(1,6))
        measured=values+[mean,sd,100*(mean-baseline)/baseline]
        expected.extend(float(r[k]) for k in ('mean','population_sd','relative_change_percent'))
        assert all(math.isclose(a,b,rel_tol=0,abs_tol=1e-10) for a,b in zip(measured,expected)),(c,t)
    print('Verified 290 archived fits, all saved metrics, and 58 task/condition summaries.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('supplement',type=Path)
    verify(parser.parse_args().supplement)
