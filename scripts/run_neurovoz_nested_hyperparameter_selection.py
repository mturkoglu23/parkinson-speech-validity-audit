"""Selection-adjusted nested tuning of the frozen NeuroVoz fusion model.

The candidate family is fixed before evaluation. Candidate and threshold selection
use inner OOF predictions only; outer folds are used once for evaluation.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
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
FEATURE_DIR = ROOT / "data/features/neurovoz_lr_selected_model_v1/participants"
OUTPUT = ROOT / "runs/neurovoz_nested_hyperparameter_selection_v1"
SEEDS = tuple(range(1001, 1021))
THRESHOLDS = np.arange(0.25, 0.7501, 0.025)
SEARCH_SEED = 20261202
RANDOM_INTERACTIONS = 27
METRIC_NAMES = ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1", "roc_auc")
BLOCKS = {
    "layer1": (0, 768),
    "layer6": (768, 1536),
    "layer11": (1536, 2304),
    "layer1_layer6": (0, 1536),
    "layer6_layer11": (768, 2304),
    "three_means": (0, 2304),
    "full_cross_layer": (0, 3840),
}
BASELINE = {
    "ssl_block": "three_means", "k_ssl": 12, "k_egemaps": 8,
    "C": 1.0, "gamma": "scale",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def candidate_key(item):
    return (item["ssl_block"], item["k_ssl"], item["k_egemaps"], item["C"], str(item["gamma"]))


def make_candidates():
    candidates = [dict(BASELINE)]
    for block in BLOCKS:
        if block != BASELINE["ssl_block"]:
            candidates.append({**BASELINE, "ssl_block": block})
    for value in (8, 24, 48):
        candidates.append({**BASELINE, "k_ssl": value})
    for value in (4, 16, 24):
        candidates.append({**BASELINE, "k_egemaps": value})
    for value in (0.1, 0.5, 2.0, 5.0, 10.0):
        candidates.append({**BASELINE, "C": value})
    for value in (0.005, 0.01, 0.05):
        candidates.append({**BASELINE, "gamma": value})

    grid = [
        {"ssl_block": block, "k_ssl": k_ssl, "k_egemaps": k_eg,
         "C": c_value, "gamma": gamma}
        for block, k_ssl, k_eg, c_value, gamma in itertools.product(
            BLOCKS, (8, 12, 24, 48), (4, 8, 16, 24),
            (0.1, 0.5, 1.0, 2.0, 5.0, 10.0), ("scale", 0.005, 0.01, 0.05)
        )
    ]
    existing = {candidate_key(item) for item in candidates}
    remaining = [item for item in grid if candidate_key(item) not in existing]
    rng = np.random.default_rng(SEARCH_SEED)
    for index in rng.choice(len(remaining), size=RANDOM_INTERACTIONS, replace=False):
        candidates.append(remaining[int(index)])
    for number, item in enumerate(candidates):
        item["candidate_id"] = f"C{number:02d}"
    if len(candidates) != 48 or len({candidate_key(item) for item in candidates}) != 48:
        raise RuntimeError("Candidate construction failure")
    return candidates


def load_data():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    participants = [row for row in protocol["participants"] if row["primary_complete_case"]]
    labels = np.asarray([int(row["label"] == "PD") for row in participants], dtype=int)
    ssl, egemaps = [], []
    for row in participants:
        with np.load(FEATURE_DIR / f"{row['speaker_id']}.npz", allow_pickle=False) as item:
            ssl.append(item["ssl"])
            egemaps.append(item["egemaps"])
    ssl = np.asarray(ssl, dtype=np.float32)
    egemaps = np.asarray(egemaps, dtype=np.float32)
    if ssl.shape != (94, 3840) or egemaps.shape != (94, 88):
        raise RuntimeError(f"Unexpected feature shapes: {ssl.shape}, {egemaps.shape}")
    return protocol, participants, labels, ssl, egemaps


def ssl_block(matrix, name):
    start, stop = BLOCKS[name]
    return matrix[:, start:stop]


def fit_bundle(candidate, ssl, egemaps, labels, indices, seed):
    ssl_matrix = ssl_block(ssl, candidate["ssl_block"])
    ssl_selector = SelectKBest(f_classif, k=candidate["k_ssl"]).fit(
        ssl_matrix[indices], labels[indices]
    )
    eg_selector = SelectKBest(f_classif, k=candidate["k_egemaps"]).fit(
        egemaps[indices], labels[indices]
    )
    matrix = np.concatenate([
        ssl_selector.transform(ssl_matrix[indices]),
        eg_selector.transform(egemaps[indices]),
    ], axis=1)
    model = Pipeline([
        ("scale", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=candidate["C"], gamma=candidate["gamma"],
                    class_weight="balanced", probability=True, random_state=seed)),
    ])
    model.fit(matrix, labels[indices])
    return ssl_selector, eg_selector, model


def predict(bundle, candidate, ssl, egemaps, indices):
    ssl_selector, eg_selector, model = bundle
    matrix = np.concatenate([
        ssl_selector.transform(ssl_block(ssl, candidate["ssl_block"])[indices]),
        eg_selector.transform(egemaps[indices]),
    ], axis=1)
    return model.predict_proba(matrix)[:, 1]


def select_threshold(labels, probabilities):
    rows = []
    for threshold in THRESHOLDS:
        predicted = probabilities >= threshold
        rows.append({
            "threshold": float(threshold),
            "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
            "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
            "roc_auc": float(roc_auc_score(labels, probabilities)),
        })
    rows.sort(key=lambda item: (-item["balanced_accuracy"], -item["macro_f1"],
                                abs(item["threshold"] - 0.5), item["threshold"]))
    return rows[0]


def candidate_complexity(candidate):
    block_width = BLOCKS[candidate["ssl_block"]][1] - BLOCKS[candidate["ssl_block"]][0]
    return (candidate["k_ssl"] + candidate["k_egemaps"], block_width,
            abs(np.log10(candidate["C"])), candidate["candidate_id"])


def choose_candidate(inner_results):
    return sorted(
        inner_results,
        key=lambda item: (-item["balanced_accuracy"], -item["macro_f1"], -item["roc_auc"],
                          *candidate_complexity(item)),
    )[0]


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


def summarize(rows, model_name):
    selected = [row for row in rows if row["model"] == model_name]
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
    if OUTPUT.exists():
        raise RuntimeError(f"Output already exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    candidates = make_candidates()
    protocol, participants, labels, ssl, egemaps = load_data()
    indices = np.arange(len(labels))
    seed_rows, predictions, selections, inner_scores = [], [], [], []

    for repeat, seed in enumerate(SEEDS, start=1):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        repeat_predictions = {"selected": [], "baseline": []}
        for fold, (fit, test) in enumerate(outer.split(indices, labels)):
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed * 100 + fold)
            all_candidate_results = []
            all_candidate_probabilities = {}
            for candidate in candidates:
                inner_probability = np.full(len(fit), np.nan)
                for train_position, valid_position in inner.split(fit, labels[fit]):
                    train, valid = fit[train_position], fit[valid_position]
                    bundle = fit_bundle(candidate, ssl, egemaps, labels, train, seed)
                    inner_probability[valid_position] = predict(
                        bundle, candidate, ssl, egemaps, valid
                    )
                selected_threshold = select_threshold(labels[fit], inner_probability)
                result = {**candidate, **selected_threshold}
                all_candidate_results.append(result)
                all_candidate_probabilities[candidate["candidate_id"]] = inner_probability
                inner_scores.append({"repeat": repeat, "seed": seed, "fold": fold, **result})

            selected = choose_candidate(all_candidate_results)
            baseline = next(item for item in all_candidate_results if item["candidate_id"] == "C00")
            for model_name, choice in (("selected", selected), ("baseline", baseline)):
                candidate = next(item for item in candidates
                                 if item["candidate_id"] == choice["candidate_id"])
                bundle = fit_bundle(candidate, ssl, egemaps, labels, fit, seed)
                probability = predict(bundle, candidate, ssl, egemaps, test)
                predicted = (probability >= choice["threshold"]).astype(int)
                selections.append({
                    "repeat": repeat, "seed": seed, "fold": fold, "model": model_name,
                    **choice,
                })
                for index, prob, pred in zip(test, probability, predicted):
                    row = {
                        "repeat": repeat, "seed": seed, "fold": fold, "model": model_name,
                        "speaker_id": participants[int(index)]["speaker_id"],
                        "label": int(labels[index]), "probability_pd": float(prob),
                        "predicted_label": int(pred), "candidate_id": choice["candidate_id"],
                        "threshold": choice["threshold"],
                    }
                    repeat_predictions[model_name].append(row); predictions.append(row)
            print(f"repeat {repeat}/20 fold {fold + 1}/5 selected={selected['candidate_id']} "
                  f"innerBA={selected['balanced_accuracy']:.4f}", flush=True)

        for model_name, rows in repeat_predictions.items():
            y = np.asarray([row["label"] for row in rows])
            probability = np.asarray([row["probability_pd"] for row in rows])
            predicted = np.asarray([row["predicted_label"] for row in rows])
            result = metrics(y, probability, predicted)
            seed_rows.append({"repeat": repeat, "seed": seed, "model": model_name, **result})
            print(f"repeat {repeat}/20 {model_name}: BA={result['balanced_accuracy']:.4f} "
                  f"AUC={result['roc_auc']:.4f}", flush=True)

    write_csv(OUTPUT / "seed_results.csv", seed_rows)
    write_csv(OUTPUT / "oof_predictions.csv", predictions)
    write_csv(OUTPUT / "fold_selections.csv", selections)
    write_csv(OUTPUT / "inner_candidate_scores.csv", inner_scores)
    selection_counts = {}
    for row in selections:
        if row["model"] == "selected":
            selection_counts[row["candidate_id"]] = selection_counts.get(row["candidate_id"], 0) + 1
    result = {
        "dataset": "NeuroVoz v1.0.0", "participants": len(participants),
        "classes": {"HC": int((labels == 0).sum()), "PD": int((labels == 1).sum())},
        "candidate_count": len(candidates), "candidate_generation_seed": SEARCH_SEED,
        "candidate_family": candidates, "threshold_grid": [0.25, 0.75, 0.025],
        "evaluation": "20x repeated 5-fold outer / 4-fold inner speaker-level nested CV",
        "test_used_for_selection": False, "protocol_sha256": sha256(PROTOCOL),
        "summary": {"selected": summarize(seed_rows, "selected"),
                    "baseline": summarize(seed_rows, "baseline")},
        "selection_counts": dict(sorted(selection_counts.items(), key=lambda item: -item[1])),
        "mean_paired_delta_selected_minus_baseline": {
            metric: float(np.mean([
                next(row[metric] for row in seed_rows if row["seed"] == seed and row["model"] == "selected") -
                next(row[metric] for row in seed_rows if row["seed"] == seed and row["model"] == "baseline")
                for seed in SEEDS
            ])) for metric in METRIC_NAMES
        },
    }
    (OUTPUT / "protocol.json").write_text(json.dumps({
        "source_protocol": str(PROTOCOL.relative_to(ROOT)), "source_protocol_sha256": sha256(PROTOCOL),
        "candidates": candidates, "seeds": list(SEEDS), "outer_folds": 5, "inner_folds": 4,
        "selection_objective": "inner OOF balanced accuracy, then macro-F1, AUC, lower complexity",
        "test_used_for_selection": False,
    }, indent=2), encoding="utf-8")
    (OUTPUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
