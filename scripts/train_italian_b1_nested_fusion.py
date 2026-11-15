"""Nested speaker-independent Drift-GFCC late fusion on controlled Italian B1/native-16k data."""
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]


def load_features(protocol, cache):
    ssl, egemaps, gtcc = [], [], []
    for row in protocol['rows']:
        with np.load(cache / f'{row["speaker_id"]}.npz', allow_pickle=False) as item:
            ssl.append(item['ssl']); egemaps.append(item['egemaps']); gtcc.append(item['gtcc_egemaps'])
    return np.stack(ssl), np.stack(egemaps), np.stack(gtcc)


def fit_drift(ssl, egemaps, labels, indices, cfg):
    ssl_selector = SelectKBest(f_classif, k=cfg['drift_ssl_selected_features'])
    egemaps_selector = SelectKBest(f_classif, k=cfg['drift_egemaps_selected_features'])
    x = np.concatenate([ssl_selector.fit_transform(ssl[indices], labels[indices]),
                        egemaps_selector.fit_transform(egemaps[indices], labels[indices])], axis=1)
    model = Pipeline([('scale', StandardScaler()),
                      ('svc', SVC(**cfg['drift_svm'], random_state=cfg['seed']))])
    model.fit(x, labels[indices])
    return ssl_selector, egemaps_selector, model


def predict_drift(bundle, ssl, egemaps, indices):
    ssl_selector, egemaps_selector, model = bundle
    x = np.concatenate([ssl_selector.transform(ssl[indices]),
                        egemaps_selector.transform(egemaps[indices])], axis=1)
    return model.predict_proba(x)[:, 1]


def fit_gtcc(gtcc, labels, indices, cfg):
    model = Pipeline([('scale', StandardScaler()),
                      ('svc', SVC(**cfg['gtcc_svm'], random_state=cfg['seed']))])
    model.fit(gtcc[indices], labels[indices])
    return model


def choose_fusion(labels, drift_probability, gtcc_probability, cfg):
    candidates = []
    for weight in cfg['fusion_drift_weight_grid']:
        probability = weight * drift_probability + (1 - weight) * gtcc_probability
        for threshold in cfg['fusion_threshold_grid']:
            predicted = probability >= threshold
            candidates.append({'weight': float(weight), 'threshold': float(threshold),
                               'balanced_accuracy': float(balanced_accuracy_score(labels, predicted)),
                               'macro_f1': float(f1_score(labels, predicted, average='macro', zero_division=0))})
    candidates.sort(key=lambda x: (-x['balanced_accuracy'], -x['macro_f1'],
                                   abs(x['threshold'] - 0.5), abs(x['weight'] - 0.5),
                                   x['threshold'], x['weight']))
    return candidates[0], candidates


def metrics(labels, probabilities, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {'accuracy': float(accuracy_score(labels, predictions)),
            'balanced_accuracy': float(balanced_accuracy_score(labels, predictions)),
            'sensitivity': float(tp / (tp + fn)), 'specificity': float(tn / (tn + fp)),
            'macro_f1': float(f1_score(labels, predictions, average='macro', zero_division=0)),
            'roc_auc': float(roc_auc_score(labels, probabilities)),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def main():
    run = ROOT / 'runs/nested_drift_gtcc_fusion_italian_b1_16k_v1'
    if (run / 'results.json').exists():
        raise RuntimeError('Completed run exists; refusing repeated test evaluation')
    protocol_bytes = (run / 'protocol.json').read_bytes()
    protocol = json.loads(protocol_bytes)
    cfg = protocol['config']
    cache = ROOT / 'data/features' / cfg['experiment']
    provenance = json.loads((cache / 'provenance.json').read_text())
    if provenance['config'] != cfg or provenance['labels_used_during_extraction']:
        raise RuntimeError('Feature provenance mismatch')
    ssl, egemaps, gtcc = load_features(protocol, cache)
    labels = np.array([int(row['label'] == 'PD') for row in protocol['rows']])
    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    predictions, details = [], []
    for split in protocol['folds']:
        fold = split['fold']; fit = np.asarray(split['fit']); test = np.asarray(split['test'])
        inner = StratifiedKFold(n_splits=cfg['inner_folds'], shuffle=True,
                               random_state=cfg['seed'] * 100 + fold)
        inner_drift = np.full(len(fit), np.nan); inner_gtcc = np.full(len(fit), np.nan)
        inner_splits = []
        for inner_fold, (train_pos, valid_pos) in enumerate(inner.split(fit, labels[fit])):
            train_idx, valid_idx = fit[train_pos], fit[valid_pos]
            drift_bundle = fit_drift(ssl, egemaps, labels, train_idx, cfg)
            gtcc_model = fit_gtcc(gtcc, labels, train_idx, cfg)
            inner_drift[valid_pos] = predict_drift(drift_bundle, ssl, egemaps, valid_idx)
            inner_gtcc[valid_pos] = gtcc_model.predict_proba(gtcc[valid_idx])[:, 1]
            inner_splits.append({'inner_fold': inner_fold, 'train_indices': train_idx.tolist(),
                                 'validation_indices': valid_idx.tolist()})
        selected, candidates = choose_fusion(labels[fit], inner_drift, inner_gtcc, cfg)
        drift_bundle = fit_drift(ssl, egemaps, labels, fit, cfg)
        gtcc_model = fit_gtcc(gtcc, labels, fit, cfg)
        pd = predict_drift(drift_bundle, ssl, egemaps, test)
        pg = gtcc_model.predict_proba(gtcc[test])[:, 1]
        pf = selected['weight'] * pd + (1 - selected['weight']) * pg
        decision = pf >= selected['threshold']
        for index, p_drift, p_gtcc, p_fused, predicted in zip(test, pd, pg, pf, decision):
            predictions.append({'fold': fold, 'speaker_id': protocol['rows'][index]['global_speaker_id'],
                                'label': int(labels[index]), 'drift_probability_pd': float(p_drift),
                                'gtcc_probability_pd': float(p_gtcc), 'fused_probability_pd': float(p_fused),
                                'selected_drift_weight': selected['weight'],
                                'selected_threshold': selected['threshold'],
                                'predicted_label': int(predicted),
                                'recording_path': protocol['rows'][index]['relative_path']})
        artifact = {'drift_bundle': drift_bundle, 'gtcc_model': gtcc_model,
                    'fit_indices': fit, 'test_indices': test, 'inner_splits': inner_splits,
                    'inner_drift_probabilities': inner_drift,
                    'inner_gtcc_probabilities': inner_gtcc, 'inner_labels': labels[fit],
                    'selected': selected, 'all_candidates': candidates,
                    'protocol_sha256': protocol_hash, 'config': cfg}
        joblib.dump(artifact, run / f'fold_{fold}.joblib', compress=3)
        details.append({'fold': fold, 'fit_speakers': len(fit), 'test_speakers': len(test),
                        'selected': selected})
        print(f'Fold {fold + 1}/5: weight={selected["weight"]:.2f}, threshold={selected["threshold"]:.3f}, inner BA={selected["balanced_accuracy"]:.4f}', flush=True)
    if len(predictions) != 39 or len({row['speaker_id'] for row in predictions}) != 39:
        raise RuntimeError('OOF coverage failure')
    result = metrics(np.array([row['label'] for row in predictions]),
                     np.array([row['fused_probability_pd'] for row in predictions]),
                     np.array([row['predicted_label'] for row in predictions]))
    result.update(recordings=39, speakers=39, pd_speakers=18, hc_speakers=21,
                  cohort='native-16k B1 PD versus elderly HC', experimental=True,
                  nested_inner_oof_selection=True, test_used_for_selection=False)
    with (run / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=predictions[0].keys())
        writer.writeheader(); writer.writerows(predictions)
    (run / 'fold_details.json').write_text(json.dumps(details, indent=2), encoding='utf-8')
    (run / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        destination = ROOT / 'runs/nested_drift_gtcc_fusion_italian_b1_16k_v1/failure.log'
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('a', encoding='utf-8') as stream:
            traceback.print_exc(file=stream)
        raise
