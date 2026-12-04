"""Task-aware late fusion for the 16 NeuroVoz listen-and-repeat sentences.

All base models, reliability weights, stacker models, and thresholds are learned
inside the outer training partition. The participant is always the split unit.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "runs/neurovoz_lr_selected_model_v1/protocol.json"
RECORDING_DIR = ROOT / "data/features/neurovoz_lr_selected_model_v1/recordings"
OUTPUT_PRIMARY = ROOT / "runs/neurovoz_task_aware_fusion_v3"
OUTPUT_MATCHED = ROOT / "runs/neurovoz_task_aware_fusion_matched2_v2"
SEEDS = tuple(range(1001, 1021))
THRESHOLDS = np.arange(0.35, 0.6501, 0.025)
METHODS = ("participant_mean_baseline", "task_uniform", "task_reliability",
           "task_ridge_stacking", "hybrid_ridge_calibration")
METRIC_NAMES = ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1", "roc_auc")


def load_data():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    participants = [row for row in protocol["participants"] if row["primary_complete_case"]]
    tasks = list(protocol["expected_lr_tasks"])
    labels = np.asarray([int(row["label"] == "PD") for row in participants], dtype=int)
    ssl = np.empty((len(participants), len(tasks), 2304), dtype=np.float32)
    egemaps = np.empty((len(participants), len(tasks), 88), dtype=np.float32)
    task_position = {task: index for index, task in enumerate(tasks)}
    for participant_index, participant in enumerate(participants):
        seen = set()
        for recording in participant["recordings"]:
            position = task_position[recording["task"]]
            path = RECORDING_DIR / f"{Path(recording['relative_path']).stem}.npz"
            with np.load(path, allow_pickle=False) as item:
                ssl[participant_index, position] = item["ssl"][:2304]
                egemaps[participant_index, position] = item["egemaps"]
            seen.add(recording["task"])
        if seen != set(tasks):
            raise RuntimeError(f"Incomplete task tensor for {participant['speaker_id']}")
    return participants, tasks, labels, ssl, egemaps


def strict_matched_indices(participants, labels, caliper=2.0):
    chosen = []
    for sex in (0.0, 1.0):
        pd = np.asarray([i for i, row in enumerate(participants)
                         if labels[i] == 1 and str(row["age"]).strip() and
                         str(row["sex"]).strip() and float(row["sex"]) == sex])
        hc = np.asarray([i for i, row in enumerate(participants)
                         if labels[i] == 0 and str(row["age"]).strip() and
                         str(row["sex"]).strip() and float(row["sex"]) == sex])
        costs = np.abs(np.asarray([float(participants[i]["age"]) for i in pd])[:, None] -
                       np.asarray([float(participants[i]["age"]) for i in hc])[None, :])
        pd_pos, hc_pos = linear_sum_assignment(costs)
        chosen.extend([int(pd[p]) for p, h in zip(pd_pos, hc_pos) if costs[p, h] <= caliper])
        chosen.extend([int(hc[h]) for p, h in zip(pd_pos, hc_pos) if costs[p, h] <= caliper])
    return np.asarray(sorted(chosen), dtype=int)


def classifier(seed):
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
    model = classifier(seed)
    model.fit(matrix, labels[indices])
    return ssl_selector, eg_selector, model


def predict_base(bundle, ssl, egemaps, indices):
    ssl_selector, eg_selector, model = bundle
    matrix = np.concatenate([
        ssl_selector.transform(ssl[indices]), eg_selector.transform(egemaps[indices])
    ], axis=1)
    return model.predict_proba(matrix)[:, 1]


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


def make_stacker(seed):
    return Pipeline([
        ("scale", StandardScaler()),
        ("logistic", LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000,
                                         random_state=seed)),
    ])


def make_hybrid(seed):
    return Pipeline([
        ("scale", StandardScaler()),
        ("logistic", LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000,
                                         random_state=seed)),
    ])


def task_weights(labels, probabilities):
    aucs = np.asarray([roc_auc_score(labels, probabilities[:, index])
                       for index in range(probabilities.shape[1])])
    raw = np.maximum(aucs - 0.5, 0.01) ** 2
    return raw / raw.sum(), aucs


def metrics(labels, probabilities, predictions):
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


def summarize(rows, method):
    selected = [row for row in rows if row["method"] == method]
    return {
        metric: {
            "mean": float(np.mean([row[metric] for row in selected])),
            "sd": float(np.std([row[metric] for row in selected], ddof=1)),
            "min": float(np.min([row[metric] for row in selected])),
            "max": float(np.max([row[metric] for row in selected])),
        } for metric in METRIC_NAMES
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("primary", "matched2"), default="primary")
    args = parser.parse_args()
    output = OUTPUT_PRIMARY if args.cohort == "primary" else OUTPUT_MATCHED
    if output.exists():
        raise RuntimeError(f"Output already exists: {output}")
    output.mkdir(parents=True)
    participants, tasks, labels, task_ssl, task_eg = load_data()
    if args.cohort == "matched2":
        keep = strict_matched_indices(participants, labels)
        participants = [participants[i] for i in keep]
        labels, task_ssl, task_eg = labels[keep], task_ssl[keep], task_eg[keep]
    mean_ssl, mean_eg = task_ssl.mean(axis=1), task_eg.mean(axis=1)
    indices = np.arange(len(labels))
    seed_rows, predictions, fold_rows, task_rows = [], [], [], []

    for repeat, seed in enumerate(SEEDS, start=1):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        repeat_predictions = {method: [] for method in METHODS}
        for fold, (fit, test) in enumerate(outer.split(indices, labels)):
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed * 100 + fold)
            inner_task = np.full((len(fit), len(tasks)), np.nan)
            inner_baseline = np.full(len(fit), np.nan)
            inner_splits = list(inner.split(fit, labels[fit]))
            for train_position, valid_position in inner_splits:
                train, valid = fit[train_position], fit[valid_position]
                baseline_bundle = fit_base(mean_ssl, mean_eg, labels, train, seed)
                inner_baseline[valid_position] = predict_base(
                    baseline_bundle, mean_ssl, mean_eg, valid
                )
                for task_index in range(len(tasks)):
                    bundle = fit_base(task_ssl[:, task_index], task_eg[:, task_index],
                                      labels, train, seed)
                    inner_task[valid_position, task_index] = predict_base(
                        bundle, task_ssl[:, task_index], task_eg[:, task_index], valid
                    )
            if not np.isfinite(inner_task).all() or not np.isfinite(inner_baseline).all():
                raise RuntimeError("Incomplete inner OOF predictions")

            uniform_inner = inner_task.mean(axis=1)
            weights, task_aucs = task_weights(labels[fit], inner_task)
            reliability_inner = inner_task @ weights

            meta_oof = np.full(len(fit), np.nan)
            for meta_train_position, meta_valid_position in inner_splits:
                stacker = make_stacker(seed)
                stacker.fit(inner_task[meta_train_position], labels[fit][meta_train_position])
                meta_oof[meta_valid_position] = stacker.predict_proba(
                    inner_task[meta_valid_position]
                )[:, 1]
            final_stacker = make_stacker(seed)
            final_stacker.fit(inner_task, labels[fit])

            hybrid_inner = np.column_stack([inner_baseline, meta_oof])
            hybrid_oof = np.full(len(fit), np.nan)
            for hybrid_train_position, hybrid_valid_position in inner_splits:
                hybrid_model = make_hybrid(seed)
                hybrid_model.fit(hybrid_inner[hybrid_train_position],
                                 labels[fit][hybrid_train_position])
                hybrid_oof[hybrid_valid_position] = hybrid_model.predict_proba(
                    hybrid_inner[hybrid_valid_position]
                )[:, 1]
            final_hybrid = make_hybrid(seed)
            final_hybrid.fit(hybrid_inner, labels[fit])

            thresholds = {
                "participant_mean_baseline": select_threshold(labels[fit], inner_baseline),
                "task_uniform": select_threshold(labels[fit], uniform_inner),
                "task_reliability": select_threshold(labels[fit], reliability_inner),
                "task_ridge_stacking": select_threshold(labels[fit], meta_oof),
                "hybrid_ridge_calibration": select_threshold(labels[fit], hybrid_oof),
            }

            baseline_bundle = fit_base(mean_ssl, mean_eg, labels, fit, seed)
            test_baseline = predict_base(baseline_bundle, mean_ssl, mean_eg, test)
            test_task = np.empty((len(test), len(tasks)), dtype=float)
            for task_index in range(len(tasks)):
                bundle = fit_base(task_ssl[:, task_index], task_eg[:, task_index], labels, fit, seed)
                test_task[:, task_index] = predict_base(
                    bundle, task_ssl[:, task_index], task_eg[:, task_index], test
                )
                task_rows.append({
                    "repeat": repeat, "seed": seed, "fold": fold,
                    "task": tasks[task_index], "inner_auc": float(task_aucs[task_index]),
                    "reliability_weight": float(weights[task_index]),
                })
            test_stacking = final_stacker.predict_proba(test_task)[:, 1]
            method_probabilities = {
                "participant_mean_baseline": test_baseline,
                "task_uniform": test_task.mean(axis=1),
                "task_reliability": test_task @ weights,
                "task_ridge_stacking": test_stacking,
                "hybrid_ridge_calibration": final_hybrid.predict_proba(
                    np.column_stack([test_baseline, test_stacking])
                )[:, 1],
            }
            for method, probability in method_probabilities.items():
                predicted = (probability >= thresholds[method]).astype(int)
                fold_rows.append({"repeat": repeat, "seed": seed, "fold": fold,
                                  "method": method, "threshold": thresholds[method]})
                for index, prob, pred in zip(test, probability, predicted):
                    row = {
                        "repeat": repeat, "seed": seed, "fold": fold, "method": method,
                        "speaker_id": participants[int(index)]["speaker_id"],
                        "label": int(labels[index]), "probability_pd": float(prob),
                        "predicted_label": int(pred), "threshold": thresholds[method],
                    }
                    repeat_predictions[method].append(row); predictions.append(row)
            print(f"repeat {repeat}/20 fold {fold + 1}/5", flush=True)

        for method, rows in repeat_predictions.items():
            y = np.asarray([row["label"] for row in rows])
            probability = np.asarray([row["probability_pd"] for row in rows])
            predicted = np.asarray([row["predicted_label"] for row in rows])
            result = metrics(y, probability, predicted)
            seed_rows.append({"repeat": repeat, "seed": seed, "method": method, **result})
            print(f"repeat {repeat}/20 {method}: BA={result['balanced_accuracy']:.4f} "
                  f"AUC={result['roc_auc']:.4f}", flush=True)

    write_csv(output / "seed_results.csv", seed_rows)
    write_csv(output / "oof_predictions.csv", predictions)
    write_csv(output / "fold_thresholds.csv", fold_rows)
    write_csv(output / "task_reliability.csv", task_rows)
    summary = {method: summarize(seed_rows, method) for method in METHODS}
    baseline_by_seed = {row["seed"]: row for row in seed_rows
                        if row["method"] == "participant_mean_baseline"}
    deltas = {}
    for method in METHODS[1:]:
        comparison = {row["seed"]: row for row in seed_rows if row["method"] == method}
        deltas[method] = {
            metric: float(np.mean([comparison[seed][metric] - baseline_by_seed[seed][metric]
                                   for seed in SEEDS]))
            for metric in METRIC_NAMES
        }
    task_summary = {}
    for task in tasks:
        selected = [row for row in task_rows if row["task"] == task]
        task_summary[task] = {
            "mean_inner_auc": float(np.mean([row["inner_auc"] for row in selected])),
            "sd_inner_auc": float(np.std([row["inner_auc"] for row in selected], ddof=1)),
            "mean_reliability_weight": float(np.mean([row["reliability_weight"] for row in selected])),
        }
    result = {
        "dataset": "NeuroVoz v1.0.0", "cohort": args.cohort,
        "participants": len(participants), "tasks": tasks,
        "evaluation": "20x repeated 5-fold outer / 4-fold inner speaker-level nested CV",
        "base_model": "three wav2vec2 layer means + eGeMAPSv02 + fold-local ANOVA + RBF-SVM",
        "stacker": "fixed L2 logistic regression, C=0.1",
        "hybrid": "fixed L2 logistic calibration of participant-mean and task-stacking scores, C=0.1",
        "reliability": "normalized squared positive inner-OOF task AUC above 0.5",
        "test_used_for_selection": False, "summary": summary,
        "mean_paired_delta_vs_participant_mean": deltas,
        "task_summary": dict(sorted(task_summary.items(),
                                    key=lambda item: -item[1]["mean_inner_auc"])),
    }
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "protocol.json").write_text(json.dumps({
        "source_protocol": str(PROTOCOL.relative_to(ROOT)), "seeds": list(SEEDS),
        "cohort": args.cohort, "participants": len(participants),
        "outer_folds": 5, "inner_folds": 4, "methods": list(METHODS),
        "test_used_for_selection": False,
    }, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
