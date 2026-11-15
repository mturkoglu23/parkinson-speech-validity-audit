"""Nested selection among all ten representation families on MDVR-KCL.

Each outer-development partition selects the representation family, threshold, and
optional fusion weight using only inner out-of-fold predictions. The selected family is
then refitted on the complete outer-development partition and applied once to the outer
test speakers.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_matched_representation_ablation import (
    VARIANTS, fit_single, fit_ssl_plus_egemaps, load_dataset, metrics,
    predict_single, predict_ssl_plus_egemaps, select_fusion, select_threshold,
)


SEEDS = tuple(range(1001, 1021))
COMBINED = {"layer1_plus_egemaps", "three_layer_means_plus_egemaps",
            "cross_layer_plus_egemaps", "claf_late_fusion"}


def inner_candidate(variant, fit, fold, seed, labels, matrices):
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed * 100 + fold)
    primary = np.full(len(fit), np.nan)
    secondary = np.full(len(fit), np.nan)
    for train_pos, valid_pos in inner.split(fit, labels[fit]):
        train, valid = fit[train_pos], fit[valid_pos]
        if variant in COMBINED:
            model = fit_ssl_plus_egemaps(variant, matrices, labels, train, seed)
            primary[valid_pos] = predict_ssl_plus_egemaps(model, matrices, valid)
            if variant == "claf_late_fusion":
                acoustic = fit_single("gfcc_egemaps", matrices, labels, train, seed)
                secondary[valid_pos] = predict_single(acoustic, valid)
        else:
            model = fit_single(variant, matrices, labels, train, seed)
            primary[valid_pos] = predict_single(model, valid)
    if variant == "claf_late_fusion":
        selected = select_fusion(labels[fit], primary, secondary)
        probability = selected["weight"] * primary + (1 - selected["weight"]) * secondary
    else:
        selected = select_threshold(labels[fit], primary)
        probability = primary
    prediction = probability >= selected["threshold"]
    return {
        "variant": variant,
        "balanced_accuracy": float(balanced_accuracy_score(labels[fit], prediction)),
        "macro_f1": float(f1_score(labels[fit], prediction, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels[fit], probability)),
        **selected,
    }


def outer_probability(candidate, fit, test, seed, labels, matrices):
    variant = candidate["variant"]
    if variant in COMBINED:
        model = fit_ssl_plus_egemaps(variant, matrices, labels, fit, seed)
        primary = predict_ssl_plus_egemaps(model, matrices, test)
        if variant == "claf_late_fusion":
            acoustic = fit_single("gfcc_egemaps", matrices, labels, fit, seed)
            secondary = predict_single(acoustic, test)
            return candidate["weight"] * primary + (1 - candidate["weight"]) * secondary
        return primary
    model = fit_single(variant, matrices, labels, fit, seed)
    return predict_single(model, test)


def main():
    protocol, labels, matrices, _ = load_dataset("mdvr")
    indices = np.arange(len(labels))
    seed_rows, selection_rows, prediction_rows = [], [], []
    for repeat, seed in enumerate(SEEDS, start=1):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        pooled = []
        for fold, (fit, test) in enumerate(outer.split(indices, labels)):
            candidates = [inner_candidate(v, fit, fold, seed, labels, matrices) for v in VARIANTS]
            candidates.sort(key=lambda x: (-x["balanced_accuracy"], -x["macro_f1"],
                                           -x["roc_auc"], VARIANTS.index(x["variant"])))
            selected = candidates[0]
            probability = outer_probability(selected, fit, test, seed, labels, matrices)
            prediction = probability >= selected["threshold"]
            selection_rows.append({"repeat": repeat, "seed": seed, "fold": fold, **selected})
            for index, prob, pred in zip(test, probability, prediction):
                row = {"repeat": repeat, "seed": seed, "fold": fold,
                       "speaker_id": protocol["rows"][int(index)]["global_speaker_id"],
                       "label": int(labels[index]), "probability_pd": float(prob),
                       "predicted_label": int(pred), "selected_variant": selected["variant"],
                       "selected_threshold": selected["threshold"],
                       "selected_weight": selected.get("weight", "")}
                prediction_rows.append(row); pooled.append(row)
        result = metrics(np.asarray([r["label"] for r in pooled]),
                         np.asarray([r["probability_pd"] for r in pooled]),
                         np.asarray([r["predicted_label"] for r in pooled]))
        seed_rows.append({"repeat": repeat, "seed": seed, **result})
        print(f"completed {repeat}/{len(SEEDS)}", flush=True)

    output = ROOT / "runs" / "nested_family_selection_mdvr_v1"
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("seed_results.csv", seed_rows),
                           ("fold_selections.csv", selection_rows),
                           ("oof_predictions.csv", prediction_rows)):
        with (output / filename).open("w", newline="", encoding="utf-8-sig") as stream:
            fieldnames = list(dict.fromkeys(key for row in rows for key in row.keys()))
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader(); writer.writerows(rows)
    summary = {}
    for key in ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1", "roc_auc"):
        values = np.asarray([row[key] for row in seed_rows])
        summary[key] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
                        "min": float(values.min()), "max": float(values.max())}
    result = {
        "dataset": "mdvr", "outer_seeds": list(SEEDS), "outer_folds": 5,
        "inner_folds": 4, "candidate_variants": list(VARIANTS),
        "family_selection": "inner OOF BA, then macro-F1, AUC, and fixed VARIANTS order",
        "summary": summary,
        "selection_counts_over_100_outer_folds": dict(Counter(r["variant"] for r in selection_rows)),
        "note": "The family-selection procedure was added after review and remains an internal sensitivity analysis on reused cohorts.",
    }
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
