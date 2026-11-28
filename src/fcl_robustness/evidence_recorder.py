"""Observational fold export; does not change fitting, inputs or metrics."""
import json
import os
from pathlib import Path

import mlflow
import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error


def save_fold_evidence(fold, model, X_test, y_test, sample_ids, train_idx, test_idx,
                       labels, metrics, config):
    root = Path(os.environ['EVIDENCE_DIR'])
    root.mkdir(parents=True, exist_ok=True)
    assert not np.intersect1d(sample_ids[train_idx], sample_ids[test_idx]).size
    prediction = model.predict(X_test)
    primary = 'f1_score' if config.training.fault_target == 'fault_class' else 'mae'
    score = (f1_score(y_test, prediction, average='macro', zero_division=0)
             if primary == 'f1_score' else mean_absolute_error(y_test, prediction))
    assert np.isclose(score, metrics[primary], rtol=0, atol=1e-12)
    np.savez_compressed(root / 'fold_evidence.npz', y_true=y_test, y_pred=prediction,
                        train_idx=train_idx, test_idx=test_idx, sample_ids=sample_ids,
                        source_window_row=labels.index.to_numpy(),
                        start_time=labels['start_time'].to_numpy(dtype=float))
    info = {'fold': fold, 'metrics': metrics, 'n_train': len(train_idx),
            'n_test': len(test_idx), 'n_iter': int(model.n_iter_),
            'loss_curve': [float(x) for x in model.loss_curve_],
            'validation_scores': getattr(model, 'validation_scores_', None),
            'model_parameters': model.get_params(),
            'source_tree_sha256': os.environ['SOURCE_TREE_SHA256'],
            'prediction_rescore_matches': True, 'episode_groups_disjoint': True}
    (root / 'fold_evidence.json').write_text(json.dumps(info, indent=2, default=str)+'\n')
    mlflow.set_tags({'source_tree_sha256': os.environ['SOURCE_TREE_SHA256'],
                     'evidence_directory': str(root), 'pilot_only': 'false', 'diagnostic_only': 'false'})


def self_test():
    import tempfile
    from types import SimpleNamespace
    import pandas as pd
    class Model:
        n_iter_ = 1
        loss_curve_ = [1.0]
        def predict(self, X): return np.array([0, 1])
        def get_params(self): return {'random_state': 42}
    with tempfile.TemporaryDirectory() as d:
        os.environ['EVIDENCE_DIR'] = d
        os.environ['SOURCE_TREE_SHA256'] = 'self-test'
        original = mlflow.set_tags
        mlflow.set_tags = lambda _: None
        try:
            save_fold_evidence(1, Model(), np.zeros((2, 1)), np.array([0, 1]),
                               np.array([1, 1, 2, 2]), np.array([0, 1]), np.array([2, 3]),
                               pd.DataFrame({'start_time': [0., 1., 2., 3.]}),
                               {'f1_score': 1.0}, SimpleNamespace(training=SimpleNamespace(fault_target='fault_class')))
            with np.load(Path(d)/'fold_evidence.npz', allow_pickle=False) as a:
                assert np.array_equal(a['y_pred'], [0, 1])
            assert json.loads((Path(d)/'fold_evidence.json').read_text())['prediction_rescore_matches']
        finally:
            mlflow.set_tags = original


if __name__ == '__main__':
    self_test()
