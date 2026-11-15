"""Post-hoc nuisance-only and fold-local residualized fusion diagnostics for Italian B1."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from train_italian_b1_nested_fusion import choose_fusion, load_features, metrics


def nuisance_matrix(rows):
    return np.asarray([[np.log(float(row['duration_seconds']) + 1e-9),
                        np.log(float(row['rms']) + 1e-9),
                        np.log(float(row['peak_abs']) + 1e-9),
                        float(row['zero_fraction'])] for row in rows], dtype=np.float64)


def fit_residualizer(matrix, nuisance, train):
    scaler = StandardScaler().fit(nuisance[train])
    design = np.column_stack([np.ones(len(train)), scaler.transform(nuisance[train])])
    coefficients = np.linalg.lstsq(design, matrix[train], rcond=None)[0]
    return scaler, coefficients


def transform_residualizer(matrix, nuisance, indices, residualizer):
    scaler, coefficients = residualizer
    design = np.column_stack([np.ones(len(indices)), scaler.transform(nuisance[indices])])
    return (matrix[indices] - design @ coefficients).astype(np.float32)


def fit_drift(ssl, egemaps, labels, cfg):
    ssl_selector = SelectKBest(f_classif, k=cfg['drift_ssl_selected_features'])
    eg_selector = SelectKBest(f_classif, k=cfg['drift_egemaps_selected_features'])
    x = np.concatenate([ssl_selector.fit_transform(ssl, labels),
                        eg_selector.fit_transform(egemaps, labels)], axis=1)
    model = Pipeline([('scale', StandardScaler()),
                      ('svc', SVC(**cfg['drift_svm'], random_state=cfg['seed']))])
    model.fit(x, labels)
    return ssl_selector, eg_selector, model


def predict_drift(bundle, ssl, egemaps):
    ssl_selector, eg_selector, model = bundle
    x = np.concatenate([ssl_selector.transform(ssl), eg_selector.transform(egemaps)], axis=1)
    return model.predict_proba(x)[:, 1]


def fit_gtcc(gtcc, labels, cfg):
    model = Pipeline([('scale', StandardScaler()),
                      ('svc', SVC(**cfg['gtcc_svm'], random_state=cfg['seed']))])
    model.fit(gtcc, labels)
    return model


def main():
    run = ROOT / 'runs/italian_b1_confound_control_v2'
    if (run / 'results.json').exists():
        raise RuntimeError('Completed run exists; refusing repeated evaluation')
    protocol_bytes = (run / 'protocol.json').read_bytes()
    protocol = json.loads(protocol_bytes); cfg = protocol['config']
    source_cache = ROOT / cfg['source_features']
    ssl, egemaps, gtcc = load_features(protocol, source_cache)
    labels = np.array([int(row['label'] == 'PD') for row in protocol['rows']])
    nuisance = nuisance_matrix(protocol['rows'])
    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    predictions, details = [], []
    for split in protocol['folds']:
        fold = split['fold']; fit = np.asarray(split['fit']); test = np.asarray(split['test'])
        quality_model = Pipeline([('scale', StandardScaler()),
                                  ('svc', SVC(kernel='rbf', C=1.0, gamma='scale',
                                              class_weight='balanced', probability=True,
                                              random_state=cfg['seed']))])
        quality_model.fit(nuisance[fit], labels[fit])
        quality_probability = quality_model.predict_proba(nuisance[test])[:, 1]
        inner = StratifiedKFold(n_splits=cfg['inner_folds'], shuffle=True,
                               random_state=cfg['seed'] * 100 + fold)
        inner_drift = np.full(len(fit), np.nan); inner_gtcc = np.full(len(fit), np.nan)
        inner_splits = []
        for inner_fold, (train_pos, valid_pos) in enumerate(inner.split(fit, labels[fit])):
            train_idx, valid_idx = fit[train_pos], fit[valid_pos]
            ssl_res = fit_residualizer(ssl, nuisance, train_idx)
            eg_res = fit_residualizer(egemaps, nuisance, train_idx)
            gtcc_res = fit_residualizer(gtcc, nuisance, train_idx)
            drift_model = fit_drift(transform_residualizer(ssl, nuisance, train_idx, ssl_res),
                                    transform_residualizer(egemaps, nuisance, train_idx, eg_res),
                                    labels[train_idx], cfg)
            gtcc_model = fit_gtcc(transform_residualizer(gtcc, nuisance, train_idx, gtcc_res),
                                  labels[train_idx], cfg)
            inner_drift[valid_pos] = predict_drift(drift_model,
                                                   transform_residualizer(ssl, nuisance, valid_idx, ssl_res),
                                                   transform_residualizer(egemaps, nuisance, valid_idx, eg_res))
            inner_gtcc[valid_pos] = gtcc_model.predict_proba(
                transform_residualizer(gtcc, nuisance, valid_idx, gtcc_res))[:, 1]
            inner_splits.append({'inner_fold': inner_fold, 'train_indices': train_idx.tolist(),
                                 'validation_indices': valid_idx.tolist()})
        selected, candidates = choose_fusion(labels[fit], inner_drift, inner_gtcc, cfg)
        ssl_res = fit_residualizer(ssl, nuisance, fit)
        eg_res = fit_residualizer(egemaps, nuisance, fit)
        gtcc_res = fit_residualizer(gtcc, nuisance, fit)
        drift_model = fit_drift(transform_residualizer(ssl, nuisance, fit, ssl_res),
                                transform_residualizer(egemaps, nuisance, fit, eg_res), labels[fit], cfg)
        gtcc_model = fit_gtcc(transform_residualizer(gtcc, nuisance, fit, gtcc_res), labels[fit], cfg)
        pd = predict_drift(drift_model, transform_residualizer(ssl, nuisance, test, ssl_res),
                           transform_residualizer(egemaps, nuisance, test, eg_res))
        pg = gtcc_model.predict_proba(transform_residualizer(gtcc, nuisance, test, gtcc_res))[:, 1]
        pf = selected['weight'] * pd + (1 - selected['weight']) * pg
        decision = pf >= selected['threshold']
        quality_decision = quality_probability >= 0.5
        for index, p_drift, p_gtcc, p_fused, pred, p_quality, q_pred in zip(
                test, pd, pg, pf, decision, quality_probability, quality_decision):
            predictions.append({'fold': fold, 'speaker_id': protocol['rows'][index]['global_speaker_id'],
                                'label': int(labels[index]),
                                'residual_drift_probability_pd': float(p_drift),
                                'residual_gtcc_probability_pd': float(p_gtcc),
                                'residual_fused_probability_pd': float(p_fused),
                                'selected_drift_weight': selected['weight'],
                                'selected_threshold': selected['threshold'],
                                'residual_predicted_label': int(pred),
                                'quality_only_probability_pd': float(p_quality),
                                'quality_only_predicted_label': int(q_pred)})
        joblib.dump({'quality_model': quality_model, 'residualizers': {'ssl': ssl_res, 'egemaps': eg_res, 'gtcc': gtcc_res},
                     'drift_model': drift_model, 'gtcc_model': gtcc_model,
                     'fit_indices': fit, 'test_indices': test, 'inner_splits': inner_splits,
                     'inner_drift': inner_drift, 'inner_gtcc': inner_gtcc,
                     'selected': selected, 'all_candidates': candidates,
                     'protocol_sha256': protocol_hash, 'config': cfg},
                    run / f'fold_{fold}.joblib', compress=3)
        details.append({'fold': fold, 'selected': selected, 'fit_speakers': len(fit), 'test_speakers': len(test)})
        print(f'Fold {fold + 1}/5: residual weight={selected["weight"]:.2f}, threshold={selected["threshold"]:.3f}', flush=True)
    residual_result = metrics(np.array([row['label'] for row in predictions]),
                              np.array([row['residual_fused_probability_pd'] for row in predictions]),
                              np.array([row['residual_predicted_label'] for row in predictions]))
    quality_result = metrics(np.array([row['label'] for row in predictions]),
                             np.array([row['quality_only_probability_pd'] for row in predictions]),
                             np.array([row['quality_only_predicted_label'] for row in predictions]))
    results = {'residualized_fusion': residual_result, 'quality_only': quality_result,
               'speakers': 39, 'analysis_type': cfg['analysis_type'],
               'test_used_for_selection': False}
    with (run / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=predictions[0].keys())
        writer.writeheader(); writer.writerows(predictions)
    (run / 'fold_details.json').write_text(json.dumps(details, indent=2), encoding='utf-8')
    (run / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        destination = ROOT / 'runs/italian_b1_confound_control_v2/failure.log'
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('a', encoding='utf-8') as stream:
            traceback.print_exc(file=stream)
        raise
