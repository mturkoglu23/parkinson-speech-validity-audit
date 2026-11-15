"""Matched nested-CV ablation on the locked MDVR and Italian participant folds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = np.arange(0.35, 0.6501, 0.025)
WEIGHTS = np.arange(0.0, 1.0001, 0.1)
VARIANTS = (
    "layer1_mean",
    "layer11_mean",
    "three_layer_means",
    "full_cross_layer",
    "egemaps_only",
    "gfcc_egemaps",
    "layer1_plus_egemaps",
    "three_layer_means_plus_egemaps",
    "cross_layer_plus_egemaps",
    "claf_late_fusion",
)


def load_dataset(dataset):
    if dataset in {"italian", "italian_vad"}:
        protocol_path = ROOT / "runs/nested_drift_gtcc_fusion_italian_b1_16k_v1/protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        cache_name = ("nested_drift_gtcc_fusion_italian_b1_16k_v1"
                      if dataset == "italian" else "italian_b1_energy_vad_v1")
        cache = ROOT / "data/features" / cache_name
        ssl, egemaps, conventional = [], [], []
        for row in protocol["rows"]:
            with np.load(cache / f"{row['speaker_id']}.npz", allow_pickle=False) as item:
                ssl.append(item["ssl"])
                egemaps.append(item["egemaps"])
                conventional.append(item["gtcc_egemaps"])
        outer = [(split["fold"], np.asarray(split["fit"]), np.asarray(split["test"]))
                 for split in protocol["folds"]]
    else:
        protocol_path = ROOT / "runs/nested_drift_gtcc_late_fusion_mdvr_reading_v1/protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        drift = ROOT / protocol["config"]["drift_feature_source"]
        acoustic = ROOT / protocol["config"]["gtcc_feature_source"]
        ssl = [np.load(drift / f"{row['speaker_id']}_ssl.npy", allow_pickle=False) for row in protocol["rows"]]
        egemaps = [np.load(drift / f"{row['speaker_id']}_egemaps.npy", allow_pickle=False) for row in protocol["rows"]]
        conventional = [np.load(acoustic / f"{row['speaker_id']}.npy", allow_pickle=False) for row in protocol["rows"]]
        outer = [(split["fold"], np.asarray(sorted(split["train"] + split["validation"])),
                  np.asarray(split["test"])) for split in protocol["folds"]]
    matrices = {
        "ssl": np.asarray(ssl, dtype=np.float32),
        "egemaps": np.asarray(egemaps, dtype=np.float32),
        "conventional": np.asarray(conventional, dtype=np.float32),
    }
    labels = np.asarray([int(row["label"] == "PD") for row in protocol["rows"]])
    if matrices["ssl"].shape[1] != 3840 or matrices["egemaps"].shape[1] != 88 or matrices["conventional"].shape[1] != 101:
        raise RuntimeError("Unexpected feature dimensions")
    return protocol, labels, matrices, outer


def selected_pipeline(k, class_weight, seed):
    steps = []
    if k is not None:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps.extend([
        ("scale", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=class_weight,
                    probability=True, random_state=seed)),
    ])
    return Pipeline(steps)


def fit_single(variant, matrices, labels, indices, seed):
    ssl = matrices["ssl"]
    if variant == "layer1_mean":
        matrix, k, weight = ssl[:, :768], 12, "balanced"
    elif variant == "layer11_mean":
        matrix, k, weight = ssl[:, 1536:2304], 12, "balanced"
    elif variant == "three_layer_means":
        matrix, k, weight = ssl[:, :2304], 12, "balanced"
    elif variant == "full_cross_layer":
        matrix, k, weight = ssl, 12, "balanced"
    elif variant == "egemaps_only":
        matrix, k, weight = matrices["egemaps"], 8, "balanced"
    elif variant == "gfcc_egemaps":
        matrix, k, weight = matrices["conventional"], None, None
    else:
        raise ValueError(variant)
    model = selected_pipeline(k, weight, seed)
    model.fit(matrix[indices], labels[indices])
    return model, matrix


def ssl_matrix_for_combined_variant(variant, matrices):
    ssl = matrices["ssl"]
    if variant == "layer1_plus_egemaps":
        return ssl[:, :768]
    if variant == "three_layer_means_plus_egemaps":
        return ssl[:, :2304]
    if variant in {"cross_layer_plus_egemaps", "claf_late_fusion"}:
        return ssl
    raise ValueError(variant)


def fit_ssl_plus_egemaps(variant, matrices, labels, indices, seed):
    ssl_matrix = ssl_matrix_for_combined_variant(variant, matrices)
    ssl_selector = SelectKBest(f_classif, k=12).fit(ssl_matrix[indices], labels[indices])
    eg_selector = SelectKBest(f_classif, k=8).fit(matrices["egemaps"][indices], labels[indices])
    train = np.concatenate([
        ssl_selector.transform(ssl_matrix[indices]),
        eg_selector.transform(matrices["egemaps"][indices]),
    ], axis=1)
    model = selected_pipeline(None, "balanced", seed)
    model.fit(train, labels[indices])
    return variant, ssl_selector, eg_selector, model


def predict_ssl_plus_egemaps(bundle, matrices, indices):
    variant, ssl_selector, eg_selector, model = bundle
    ssl_matrix = ssl_matrix_for_combined_variant(variant, matrices)
    matrix = np.concatenate([
        ssl_selector.transform(ssl_matrix[indices]),
        eg_selector.transform(matrices["egemaps"][indices]),
    ], axis=1)
    return model.predict_proba(matrix)[:, 1]


def predict_single(bundle, indices):
    model, matrix = bundle
    return model.predict_proba(matrix[indices])[:, 1]


def select_threshold(labels, probabilities):
    candidates = []
    for threshold in THRESHOLDS:
        predicted = probabilities >= threshold
        candidates.append({
            "threshold": float(threshold),
            "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
            "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        })
    candidates.sort(key=lambda item: (-item["balanced_accuracy"], -item["macro_f1"],
                                      abs(item["threshold"] - 0.5), item["threshold"]))
    return candidates[0]


def select_fusion(labels, cross_probability, conventional_probability):
    candidates = []
    for weight in WEIGHTS:
        probability = weight * cross_probability + (1.0 - weight) * conventional_probability
        for threshold in THRESHOLDS:
            predicted = probability >= threshold
            candidates.append({
                "weight": float(weight),
                "threshold": float(threshold),
                "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
                "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
            })
    candidates.sort(key=lambda item: (-item["balanced_accuracy"], -item["macro_f1"],
                                      abs(item["threshold"] - 0.5), abs(item["weight"] - 0.5),
                                      item["threshold"], item["weight"]))
    return candidates[0]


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


def run_variant(variant, protocol, labels, matrices, outer, seed):
    output = []
    selections = []
    for fold, fit, test in outer:
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed * 100 + fold)
        inner_primary = np.full(len(fit), np.nan)
        inner_secondary = np.full(len(fit), np.nan)
        for train_position, valid_position in inner.split(fit, labels[fit]):
            train = fit[train_position]
            valid = fit[valid_position]
            if variant in {"layer1_plus_egemaps", "three_layer_means_plus_egemaps",
                           "cross_layer_plus_egemaps", "claf_late_fusion"}:
                cross = fit_ssl_plus_egemaps(variant, matrices, labels, train, seed)
                inner_primary[valid_position] = predict_ssl_plus_egemaps(cross, matrices, valid)
                if variant == "claf_late_fusion":
                    conventional = fit_single("gfcc_egemaps", matrices, labels, train, seed)
                    inner_secondary[valid_position] = predict_single(conventional, valid)
            else:
                single = fit_single(variant, matrices, labels, train, seed)
                inner_primary[valid_position] = predict_single(single, valid)
        if not np.isfinite(inner_primary).all():
            raise RuntimeError(f"Incomplete inner predictions for {variant}, fold {fold}")
        if variant == "claf_late_fusion":
            selected = select_fusion(labels[fit], inner_primary, inner_secondary)
            cross = fit_ssl_plus_egemaps(variant, matrices, labels, fit, seed)
            conventional = fit_single("gfcc_egemaps", matrices, labels, fit, seed)
            primary = predict_ssl_plus_egemaps(cross, matrices, test)
            secondary = predict_single(conventional, test)
            probability = selected["weight"] * primary + (1.0 - selected["weight"]) * secondary
        elif variant in {"layer1_plus_egemaps", "three_layer_means_plus_egemaps",
                         "cross_layer_plus_egemaps"}:
            selected = select_threshold(labels[fit], inner_primary)
            cross = fit_ssl_plus_egemaps(variant, matrices, labels, fit, seed)
            probability = predict_ssl_plus_egemaps(cross, matrices, test)
        else:
            selected = select_threshold(labels[fit], inner_primary)
            single = fit_single(variant, matrices, labels, fit, seed)
            probability = predict_single(single, test)
        prediction = probability >= selected["threshold"]
        selections.append({"fold": int(fold), **selected})
        for index, prob, pred in zip(test, probability, prediction):
            output.append({
                "fold": int(fold),
                "speaker_id": protocol["rows"][int(index)]["global_speaker_id"],
                "label": int(labels[index]),
                "probability_pd": float(prob),
                "predicted_label": int(pred),
                "selected_threshold": selected["threshold"],
                "selected_weight": selected.get("weight", ""),
            })
    if len(output) != len(labels) or len({row["speaker_id"] for row in output}) != len(labels):
        raise RuntimeError(f"OOF coverage failure for {variant}")
    y = np.asarray([row["label"] for row in output])
    probability = np.asarray([row["probability_pd"] for row in output])
    prediction = np.asarray([row["predicted_label"] for row in output])
    return metrics(y, probability, prediction), output, selections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("italian", "italian_vad", "mdvr"), required=True)
    parser.add_argument("--version", default="v2")
    args = parser.parse_args()
    protocol, labels, matrices, outer = load_dataset(args.dataset)
    seed = int(protocol["config"]["seed"])
    output_dir = ROOT / f"runs/matched_representation_ablation_{args.dataset}_{args.version}"
    output_dir.mkdir(parents=True, exist_ok=False)
    all_results = {}
    all_selections = {}
    for variant in VARIANTS:
        result, predictions, selections = run_variant(variant, protocol, labels, matrices, outer, seed)
        all_results[variant] = result
        all_selections[variant] = selections
        with (output_dir / f"predictions_{variant}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=predictions[0].keys())
            writer.writeheader()
            writer.writerows(predictions)
        print(variant, json.dumps(result), flush=True)
    metadata = {
        "dataset": args.dataset,
        "participants": len(labels),
        "outer_folds": 5,
        "inner_folds": 4,
        "seed": seed,
        "variants": list(VARIANTS),
        "selection": "inner-OOF threshold; late fusion additionally selects weight",
        "test_used_for_selection": False,
    }
    (output_dir / "results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (output_dir / "fold_selections.json").write_text(json.dumps(all_selections, indent=2), encoding="utf-8")
    (output_dir / "protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
