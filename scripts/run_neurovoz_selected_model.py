"""Repeated nested participant-level evaluation of the locked NeuroVoz model."""

from __future__ import annotations

import argparse
import csv
import hashlib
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
PROTOCOL_PATH = ROOT / "runs" / "neurovoz_lr_selected_model_v1" / "protocol.json"
FEATURE_DIR = ROOT / "data" / "features" / "neurovoz_lr_selected_model_v1"
SEEDS = tuple(range(1001, 1021))
THRESHOLDS = np.arange(0.35, 0.6501, 0.025)
METRIC_NAMES = (
    "accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1", "roc_auc",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_model(config, seed):
    return Pipeline([
        ("scale", StandardScaler()),
        ("svc", SVC(
            kernel="rbf", C=config["C"], gamma=config["gamma"],
            class_weight=config["class_weight"], probability=True, random_state=seed,
        )),
    ])


def fit_bundle(ssl, egemaps, labels, indices, config, seed):
    ssl_selector = SelectKBest(f_classif, k=config["ssl_selected_features"]).fit(
        ssl[indices], labels[indices]
    )
    eg_selector = SelectKBest(f_classif, k=config["acoustic_selected_features"]).fit(
        egemaps[indices], labels[indices]
    )
    matrix = np.concatenate([
        ssl_selector.transform(ssl[indices]),
        eg_selector.transform(egemaps[indices]),
    ], axis=1)
    model = build_model(config, seed)
    model.fit(matrix, labels[indices])
    return ssl_selector, eg_selector, model


def predict(bundle, ssl, egemaps, indices):
    ssl_selector, eg_selector, model = bundle
    matrix = np.concatenate([
        ssl_selector.transform(ssl[indices]),
        eg_selector.transform(egemaps[indices]),
    ], axis=1)
    return model.predict_proba(matrix)[:, 1]


def select_threshold(labels, probabilities):
    candidates = []
    for threshold in THRESHOLDS:
        predicted = probabilities >= threshold
        candidates.append((
            -balanced_accuracy_score(labels, predicted),
            -f1_score(labels, predicted, average="macro", zero_division=0),
            abs(float(threshold) - 0.5),
            float(threshold),
        ))
    candidates.sort()
    return candidates[0][3]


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


def summarize(seed_rows):
    result = {}
    for name in METRIC_NAMES:
        values = np.asarray([row[name] for row in seed_rows], dtype=float)
        result[name] = {
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)),
            "median": float(np.median(values)),
            "min": float(values.min()),
            "max": float(values.max()),
            "q1": float(np.quantile(values, 0.25)),
            "q3": float(np.quantile(values, 0.75)),
        }
    return result


def cluster_bootstrap(predictions, seed=20261201, replicates=10000):
    by_speaker = {}
    for row in predictions:
        by_speaker.setdefault(row["global_speaker_id"], []).append(row)
    speakers = np.asarray(sorted(by_speaker))
    rng = np.random.default_rng(seed)
    ba_values = np.empty(replicates)
    auc_values = np.empty(replicates)
    for index in range(replicates):
        sampled = rng.choice(speakers, size=len(speakers), replace=True)
        rows = [row for speaker in sampled for row in by_speaker[speaker]]
        labels = np.asarray([row["label"] for row in rows], dtype=int)
        probs = np.asarray([row["probability_pd"] for row in rows], dtype=float)
        preds = np.asarray([row["predicted_label"] for row in rows], dtype=int)
        ba_values[index] = balanced_accuracy_score(labels, preds)
        auc_values[index] = roc_auc_score(labels, probs)
    labels = np.asarray([row["label"] for row in predictions], dtype=int)
    probs = np.asarray([row["probability_pd"] for row in predictions], dtype=float)
    preds = np.asarray([row["predicted_label"] for row in predictions], dtype=int)
    return {
        "seed": seed,
        "replicates": replicates,
        "unit": "participant; all repeated predictions for a sampled participant retained together",
        "pooled_balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "balanced_accuracy_95ci": [float(x) for x in np.quantile(ba_values, [0.025, 0.975])],
        "pooled_roc_auc": float(roc_auc_score(labels, probs)),
        "roc_auc_95ci": [float(x) for x in np.quantile(auc_values, [0.025, 0.975])],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("primary", "available"), required=True)
    parser.add_argument("--version", default="v1")
    arguments = parser.parse_args()

    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    config = protocol["config"]
    provenance_path = FEATURE_DIR / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance["protocol_sha256"] != sha256(PROTOCOL_PATH):
        raise RuntimeError("Feature provenance does not match the frozen protocol")
    participants = [
        row for row in protocol["participants"]
        if arguments.cohort == "available" or row["primary_complete_case"]
    ]
    labels = np.asarray([int(row["label"] == "PD") for row in participants], dtype=int)
    ssl_rows, eg_rows = [], []
    for row in participants:
        path = FEATURE_DIR / "participants" / f"{row['speaker_id']}.npz"
        with np.load(path, allow_pickle=False) as item:
            ssl_rows.append(item["ssl"][:config["ssl_feature_dim_selected_model"]])
            eg_rows.append(item["egemaps"])
    ssl = np.asarray(ssl_rows, dtype=np.float32)
    egemaps = np.asarray(eg_rows, dtype=np.float32)
    if ssl.shape != (len(participants), config["ssl_feature_dim_selected_model"]):
        raise RuntimeError(f"SSL shape mismatch: {ssl.shape}")
    if egemaps.shape != (len(participants), config["acoustic_feature_dim"]):
        raise RuntimeError(f"eGeMAPS shape mismatch: {egemaps.shape}")

    output_dir = ROOT / "runs" / f"neurovoz_selected_{arguments.cohort}_{arguments.version}"
    output_dir.mkdir(parents=True, exist_ok=False)
    seed_rows, predictions, selections = [], [], []
    all_indices = np.arange(len(labels))
    for repeat, seed in enumerate(SEEDS, start=1):
        outer = StratifiedKFold(n_splits=config["outer_folds"], shuffle=True, random_state=seed)
        repeat_predictions = []
        for fold, (fit, test) in enumerate(outer.split(all_indices, labels)):
            inner = StratifiedKFold(
                n_splits=config["inner_folds"], shuffle=True, random_state=seed * 100 + fold
            )
            inner_probabilities = np.full(len(fit), np.nan)
            for train_position, valid_position in inner.split(fit, labels[fit]):
                train = fit[train_position]
                valid = fit[valid_position]
                bundle = fit_bundle(ssl, egemaps, labels, train, config, seed)
                inner_probabilities[valid_position] = predict(bundle, ssl, egemaps, valid)
            if not np.isfinite(inner_probabilities).all():
                raise RuntimeError("Incomplete inner OOF probabilities")
            threshold = select_threshold(labels[fit], inner_probabilities)
            bundle = fit_bundle(ssl, egemaps, labels, fit, config, seed)
            probabilities = predict(bundle, ssl, egemaps, test)
            predicted = (probabilities >= threshold).astype(int)
            selections.append({
                "repeat": repeat, "seed": seed, "fold": fold,
                "selected_threshold": threshold,
                "fit_participants": len(fit), "test_participants": len(test),
            })
            for participant_index, probability, prediction in zip(test, probabilities, predicted):
                participant = participants[int(participant_index)]
                row = {
                    "repeat": repeat, "seed": seed, "fold": fold,
                    "global_speaker_id": participant["global_speaker_id"],
                    "speaker_id": participant["speaker_id"],
                    "label": int(labels[participant_index]),
                    "probability_pd": float(probability),
                    "predicted_label": int(prediction),
                    "selected_threshold": threshold,
                    "recording_count": participant["valid_lr_recordings"],
                }
                repeat_predictions.append(row)
                predictions.append(row)
        if len(repeat_predictions) != len(participants):
            raise RuntimeError("Outer OOF coverage failure")
        y = np.asarray([row["label"] for row in repeat_predictions])
        probability = np.asarray([row["probability_pd"] for row in repeat_predictions])
        prediction = np.asarray([row["predicted_label"] for row in repeat_predictions])
        result = metrics(y, probability, prediction)
        seed_rows.append({"repeat": repeat, "seed": seed, **result})
        print(
            f"{arguments.cohort} repeat {repeat}/20: "
            f"BA={result['balanced_accuracy']:.4f} AUC={result['roc_auc']:.4f}",
            flush=True,
        )

    with (output_dir / "seed_results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=seed_rows[0].keys())
        writer.writeheader(); writer.writerows(seed_rows)
    with (output_dir / "oof_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=predictions[0].keys())
        writer.writeheader(); writer.writerows(predictions)
    with (output_dir / "fold_selections.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=selections[0].keys())
        writer.writeheader(); writer.writerows(selections)

    summary = summarize(seed_rows)
    bootstrap = cluster_bootstrap(predictions)
    result = {
        "dataset": "neurovoz_v3",
        "cohort": arguments.cohort,
        "participants": len(participants),
        "classes": {"HC": int((labels == 0).sum()), "PD": int((labels == 1).sum())},
        "model": "three wav2vec2 layer means + eGeMAPSv02 + fold-local ANOVA + RBF-SVM",
        "seeds": list(SEEDS),
        "outer_folds": config["outer_folds"],
        "inner_folds": config["inner_folds"],
        "test_used_for_selection": False,
        "hyperparameter_search": False,
        "summary": summary,
        "participant_cluster_bootstrap": bootstrap,
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "feature_provenance_sha256": sha256(provenance_path),
    }
    (output_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
