"""Pre-registered pilot of task-consistency guarded fusion on NeuroVoz.

The participant-mean model is the anchor. A robust median of task-specific logits
may move the anchor by a fixed amount, attenuated by task disagreement. All base
models and thresholds are fitted inside each outer training partition. The outer
test partition is never used for model or threshold selection.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "runs/neurovoz_lr_selected_model_v1/protocol.json"
RECORDING_DIR = ROOT / "data/features/neurovoz_lr_selected_model_v1/recordings"
PILOT_OUTPUT = ROOT / "runs/neurovoz_consistency_guarded_fusion_pilot_v1"
FULL_OUTPUT = ROOT / "runs/neurovoz_consistency_guarded_fusion_full_v1"
PILOT_SEEDS = tuple(range(1001, 1006))
FULL_SEEDS = tuple(range(1001, 1021))
THRESHOLDS = np.arange(0.35, 0.6501, 0.025)
ALPHA = 0.25
BETA = 1.0
EPSILON = 1e-6
METHODS = ("participant_mean_baseline", "fixed_consistency_guarded_fusion")
METRICS = ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1", "roc_auc")


def load_data():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    participants = [row for row in protocol["participants"] if row["primary_complete_case"]]
    tasks = list(protocol["expected_lr_tasks"])
    labels = np.asarray([int(row["label"] == "PD") for row in participants], dtype=int)
    task_ssl = np.empty((len(participants), len(tasks), 2304), dtype=np.float32)
    task_egemaps = np.empty((len(participants), len(tasks), 88), dtype=np.float32)
    task_position = {task: index for index, task in enumerate(tasks)}
    for participant_index, participant in enumerate(participants):
        seen = set()
        for recording in participant["recordings"]:
            position = task_position[recording["task"]]
            path = RECORDING_DIR / f"{Path(recording['relative_path']).stem}.npz"
            with np.load(path, allow_pickle=False) as item:
                task_ssl[participant_index, position] = item["ssl"][:2304]
                task_egemaps[participant_index, position] = item["egemaps"]
            seen.add(recording["task"])
        if seen != set(tasks):
            raise RuntimeError(f"Incomplete tasks: {participant['speaker_id']}")
    return participants, tasks, labels, task_ssl, task_egemaps


def make_classifier(seed):
    return Pipeline([
        ("scale", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                    probability=True, random_state=seed)),
    ])


def fit_base(ssl, egemaps, labels, indices, seed):
    ssl_selector = SelectKBest(f_classif, k=12).fit(ssl[indices], labels[indices])
    eg_selector = SelectKBest(f_classif, k=8).fit(egemaps[indices], labels[indices])
    matrix = np.concatenate([
        ssl_selector.transform(ssl[indices]), eg_selector.transform(egemaps[indices])
    ], axis=1)
    model = make_classifier(seed)
    model.fit(matrix, labels[indices])
    return ssl_selector, eg_selector, model


def predict_base(bundle, ssl, egemaps, indices):
    ssl_selector, eg_selector, model = bundle
    matrix = np.concatenate([
        ssl_selector.transform(ssl[indices]), eg_selector.transform(egemaps[indices])
    ], axis=1)
    return model.predict_proba(matrix)[:, 1]


def logit(probability):
    clipped = np.clip(probability, EPSILON, 1.0 - EPSILON)
    return np.log(clipped / (1.0 - clipped))


def sigmoid(value):
    return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))


def guarded_fusion(baseline_probability, task_probabilities):
    baseline_logit = logit(baseline_probability)
    task_logits = logit(task_probabilities)
    task_center = np.median(task_logits, axis=1)
    disagreement = np.median(np.abs(task_logits - task_center[:, None]), axis=1)
    gate = np.exp(-BETA * disagreement)
    fused_logit = baseline_logit + ALPHA * gate * (task_center - baseline_logit)
    return sigmoid(fused_logit), disagreement, gate


def select_threshold(labels, probabilities):
    candidates = []
    for threshold in THRESHOLDS:
        predicted = probabilities >= threshold
        candidates.append((
            -balanced_accuracy_score(labels, predicted),
            -f1_score(labels, predicted, average="macro", zero_division=0),
            abs(float(threshold) - 0.5), float(threshold),
        ))
    return sorted(candidates)[0][3]


def compute_metrics(labels, probabilities, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def summarize(rows, method):
    chosen = [row for row in rows if row["method"] == method]
    return {
        metric: {
            "mean": float(np.mean([row[metric] for row in chosen])),
            "sd": float(np.std([row[metric] for row in chosen], ddof=1)),
            "min": float(np.min([row[metric] for row in chosen])),
            "max": float(np.max([row[metric] for row in chosen])),
        }
        for metric in METRICS
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    arguments = parser.parse_args()
    output = PILOT_OUTPUT if arguments.mode == "pilot" else FULL_OUTPUT
    seeds = PILOT_SEEDS if arguments.mode == "pilot" else FULL_SEEDS
    if output.exists():
        raise RuntimeError(f"Output already exists: {output}")
    output.mkdir(parents=True)
    participants, tasks, labels, task_ssl, task_egemaps = load_data()
    mean_ssl = task_ssl.mean(axis=1)
    mean_egemaps = task_egemaps.mean(axis=1)
    indices = np.arange(len(labels))
    seed_rows, predictions, fold_rows = [], [], []

    for repeat, seed in enumerate(seeds, start=1):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        repeat_rows = {method: [] for method in METHODS}
        for fold, (fit, test) in enumerate(outer.split(indices, labels)):
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed * 100 + fold)
            inner_baseline = np.full(len(fit), np.nan)
            inner_tasks = np.full((len(fit), len(tasks)), np.nan)
            for train_position, valid_position in inner.split(fit, labels[fit]):
                train, valid = fit[train_position], fit[valid_position]
                baseline_bundle = fit_base(mean_ssl, mean_egemaps, labels, train, seed)
                inner_baseline[valid_position] = predict_base(
                    baseline_bundle, mean_ssl, mean_egemaps, valid
                )
                for task_index in range(len(tasks)):
                    task_bundle = fit_base(task_ssl[:, task_index], task_egemaps[:, task_index],
                                           labels, train, seed)
                    inner_tasks[valid_position, task_index] = predict_base(
                        task_bundle, task_ssl[:, task_index], task_egemaps[:, task_index], valid
                    )
            if not np.isfinite(inner_baseline).all() or not np.isfinite(inner_tasks).all():
                raise RuntimeError("Incomplete inner OOF probabilities")
            inner_guarded, inner_disagreement, inner_gate = guarded_fusion(
                inner_baseline, inner_tasks
            )
            thresholds = {
                "participant_mean_baseline": select_threshold(labels[fit], inner_baseline),
                "fixed_consistency_guarded_fusion": select_threshold(labels[fit], inner_guarded),
            }

            baseline_bundle = fit_base(mean_ssl, mean_egemaps, labels, fit, seed)
            test_baseline = predict_base(baseline_bundle, mean_ssl, mean_egemaps, test)
            test_tasks = np.empty((len(test), len(tasks)), dtype=float)
            for task_index in range(len(tasks)):
                task_bundle = fit_base(task_ssl[:, task_index], task_egemaps[:, task_index],
                                       labels, fit, seed)
                test_tasks[:, task_index] = predict_base(
                    task_bundle, task_ssl[:, task_index], task_egemaps[:, task_index], test
                )
            test_guarded, test_disagreement, test_gate = guarded_fusion(test_baseline, test_tasks)
            method_probabilities = {
                "participant_mean_baseline": test_baseline,
                "fixed_consistency_guarded_fusion": test_guarded,
            }
            fold_rows.append({
                "repeat": repeat, "seed": seed, "fold": fold,
                "baseline_threshold": thresholds["participant_mean_baseline"],
                "guarded_threshold": thresholds["fixed_consistency_guarded_fusion"],
                "inner_mean_disagreement": float(inner_disagreement.mean()),
                "inner_mean_gate": float(inner_gate.mean()),
                "test_mean_disagreement": float(test_disagreement.mean()),
                "test_mean_gate": float(test_gate.mean()),
            })
            for method, probability in method_probabilities.items():
                predicted = (probability >= thresholds[method]).astype(int)
                for position, participant_index in enumerate(test):
                    row = {
                        "repeat": repeat, "seed": seed, "fold": fold, "method": method,
                        "speaker_id": participants[int(participant_index)]["speaker_id"],
                        "label": int(labels[participant_index]),
                        "probability_pd": float(probability[position]),
                        "predicted_label": int(predicted[position]),
                        "threshold": thresholds[method],
                        "task_disagreement": float(test_disagreement[position]),
                        "consistency_gate": float(test_gate[position]),
                    }
                    predictions.append(row); repeat_rows[method].append(row)
            print(f"repeat {repeat}/{len(seeds)} fold {fold + 1}/5", flush=True)

        for method, rows in repeat_rows.items():
            y = np.asarray([row["label"] for row in rows])
            probability = np.asarray([row["probability_pd"] for row in rows])
            predicted = np.asarray([row["predicted_label"] for row in rows])
            result = compute_metrics(y, probability, predicted)
            seed_rows.append({"repeat": repeat, "seed": seed, "method": method, **result})
            print(f"repeat {repeat}/{len(seeds)} {method}: BA={result['balanced_accuracy']:.4f} "
                  f"AUC={result['roc_auc']:.4f}", flush=True)

    write_csv(output / "seed_results.csv", seed_rows)
    write_csv(output / "oof_predictions.csv", predictions)
    write_csv(output / "fold_diagnostics.csv", fold_rows)
    baseline = {row["seed"]: row for row in seed_rows
                if row["method"] == "participant_mean_baseline"}
    guarded = {row["seed"]: row for row in seed_rows
               if row["method"] == "fixed_consistency_guarded_fusion"}
    result = {
        "dataset": "NeuroVoz v1.0.0", "participants": len(participants),
        "classes": {"HC": int((labels == 0).sum()), "PD": int((labels == 1).sum())},
        "evaluation": f"{len(seeds)}x repeated 5-fold outer / 4-fold inner speaker-level nested CV",
        "model": "fixed task-consistency guarded robust logit fusion",
        "fixed_parameters": {"alpha": ALPHA, "beta": BETA, "task_center": "median logit",
                             "task_disagreement": "median absolute logit deviation"},
        "threshold_grid": [0.35, 0.65, 0.025],
        "test_used_for_selection": False,
        "posthoc_parameter_tuning": False,
        "summary": {method: summarize(seed_rows, method) for method in METHODS},
        "mean_paired_delta_guarded_minus_baseline": {
            metric: float(np.mean([guarded[seed][metric] - baseline[seed][metric]
                                   for seed in seeds]))
            for metric in METRICS
        },
    }
    (output / "protocol.json").write_text(json.dumps({
        "source_protocol": str(PROTOCOL.relative_to(ROOT)), "seeds": list(seeds),
        "outer_folds": 5, "inner_folds": 4, "methods": list(METHODS),
        "fixed_alpha": ALPHA, "fixed_beta": BETA, "test_used_for_selection": False,
    }, indent=2), encoding="utf-8")
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
