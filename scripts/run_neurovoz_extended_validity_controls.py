"""Extended NeuroVoz validity controls requested during manuscript review.

All nuisance preprocessing, residualization, feature selection, scaling,
classification, and threshold selection are fitted inside training folds.
The script adds technical and combined residualization, an incremental
nuisance-plus-speech comparison, and size-matched random subsampling controls.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_neurovoz_critical_controls import (  # noqa: E402
    METRICS,
    SEEDS,
    base_classifier,
    compute_metrics,
    load_data,
    select_threshold,
    write_csv,
)


OUTPUT = ROOT / "runs" / "neurovoz_extended_validity_controls_v1"
VARIANTS = (
    "fusion",
    "fusion_technical_residualized",
    "fusion_combined_residualized",
    "combined_nuisance_only",
    "combined_nuisance_plus_speech",
)


def complete_nuisance(matrices, indices, kind):
    if kind == "technical":
        scaler = StandardScaler().fit(matrices["technical"][indices])
        return scaler, None, scaler.transform(matrices["technical"])
    imputer = SimpleImputer(strategy="median", add_indicator=True).fit(matrices["metadata"][indices])
    meta = imputer.transform(matrices["metadata"])
    nuisance = np.concatenate([meta, matrices["technical"]], axis=1)
    scaler = StandardScaler().fit(nuisance[indices])
    return scaler, imputer, scaler.transform(nuisance)


def fit_bundle(variant, matrices, labels, indices, seed):
    ssl = matrices["ssl"]
    egemaps = matrices["egemaps"]
    nuisance_bundle = None
    if variant in {"fusion_technical_residualized", "fusion_combined_residualized"}:
        kind = "technical" if variant == "fusion_technical_residualized" else "combined"
        scaler, imputer, nuisance = complete_nuisance(matrices, indices, kind)
        ssl_reg = LinearRegression().fit(nuisance[indices], ssl[indices])
        eg_reg = LinearRegression().fit(nuisance[indices], egemaps[indices])
        ssl = ssl - ssl_reg.predict(nuisance)
        egemaps = egemaps - eg_reg.predict(nuisance)
        nuisance_bundle = {"kind": kind, "scaler": scaler, "imputer": imputer,
                           "ssl_reg": ssl_reg, "eg_reg": eg_reg}

    if variant == "combined_nuisance_only":
        scaler, imputer, nuisance = complete_nuisance(matrices, indices, "combined")
        model = base_classifier(seed)
        model.fit(nuisance[indices], labels[indices])
        return {"model": model, "nuisance_bundle": {"kind": "combined", "scaler": scaler,
                                                       "imputer": imputer}}

    ssl_selector = SelectKBest(f_classif, k=12).fit(ssl[indices], labels[indices])
    eg_selector = SelectKBest(f_classif, k=8).fit(egemaps[indices], labels[indices])
    speech = np.concatenate([
        ssl_selector.transform(ssl[indices]), eg_selector.transform(egemaps[indices])
    ], axis=1)
    if variant == "combined_nuisance_plus_speech":
        scaler, imputer, nuisance = complete_nuisance(matrices, indices, "combined")
        speech = np.concatenate([nuisance[indices], speech], axis=1)
        nuisance_bundle = {"kind": "combined", "scaler": scaler, "imputer": imputer}
    model = base_classifier(seed)
    model.fit(speech, labels[indices])
    return {"model": model, "ssl_selector": ssl_selector, "eg_selector": eg_selector,
            "nuisance_bundle": nuisance_bundle}


def transform_nuisance(bundle, matrices):
    if bundle["kind"] == "technical":
        nuisance = matrices["technical"]
    else:
        meta = bundle["imputer"].transform(matrices["metadata"])
        nuisance = np.concatenate([meta, matrices["technical"]], axis=1)
    return bundle["scaler"].transform(nuisance)


def predict_bundle(variant, bundle, matrices, indices):
    nuisance_bundle = bundle.get("nuisance_bundle")
    if variant == "combined_nuisance_only":
        nuisance = transform_nuisance(nuisance_bundle, matrices)
        return bundle["model"].predict_proba(nuisance[indices])[:, 1]

    ssl, egemaps = matrices["ssl"], matrices["egemaps"]
    if variant in {"fusion_technical_residualized", "fusion_combined_residualized"}:
        nuisance = transform_nuisance(nuisance_bundle, matrices)
        ssl = ssl - nuisance_bundle["ssl_reg"].predict(nuisance)
        egemaps = egemaps - nuisance_bundle["eg_reg"].predict(nuisance)
    speech = np.concatenate([
        bundle["ssl_selector"].transform(ssl[indices]),
        bundle["eg_selector"].transform(egemaps[indices]),
    ], axis=1)
    if variant == "combined_nuisance_plus_speech":
        nuisance = transform_nuisance(nuisance_bundle, matrices)
        speech = np.concatenate([nuisance[indices], speech], axis=1)
    return bundle["model"].predict_proba(speech)[:, 1]


def evaluate_variants(participants, labels, matrices):
    seed_rows, predictions, selections = [], [], []
    indices = np.arange(len(labels))
    for variant in VARIANTS:
        for repeat, seed in enumerate(SEEDS, 1):
            outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            repeat_rows = []
            for fold, (fit, test) in enumerate(outer.split(indices, labels)):
                inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed * 100 + fold)
                inner_prob = np.full(len(fit), np.nan)
                for train_pos, valid_pos in inner.split(fit, labels[fit]):
                    train, valid = fit[train_pos], fit[valid_pos]
                    bundle = fit_bundle(variant, matrices, labels, train, seed)
                    inner_prob[valid_pos] = predict_bundle(variant, bundle, matrices, valid)
                threshold = select_threshold(labels[fit], inner_prob)
                bundle = fit_bundle(variant, matrices, labels, fit, seed)
                probability = predict_bundle(variant, bundle, matrices, test)
                predicted = (probability >= threshold).astype(int)
                selections.append({"variant": variant, "repeat": repeat, "seed": seed,
                                   "fold": fold, "threshold": threshold})
                for index, probability_value, predicted_value in zip(test, probability, predicted):
                    row = {"variant": variant, "repeat": repeat, "seed": seed, "fold": fold,
                           "speaker_id": participants[int(index)]["speaker_id"],
                           "label": int(labels[index]), "probability_pd": float(probability_value),
                           "predicted_label": int(predicted_value)}
                    repeat_rows.append(row); predictions.append(row)
            y = np.asarray([row["label"] for row in repeat_rows])
            prob = np.asarray([row["probability_pd"] for row in repeat_rows])
            pred = np.asarray([row["predicted_label"] for row in repeat_rows])
            metrics = compute_metrics(y, prob, pred)
            seed_rows.append({"variant": variant, "repeat": repeat, "seed": seed, **metrics})
            print(f"{variant} {repeat}/20 BA={metrics['balanced_accuracy']:.4f} AUC={metrics['roc_auc']:.4f}", flush=True)
    return seed_rows, predictions, selections


def summarize(seed_rows):
    output = {}
    for variant in VARIANTS:
        rows = [row for row in seed_rows if row["variant"] == variant]
        output[variant] = {
            metric: {"mean": float(np.mean([r[metric] for r in rows])),
                     "sd": float(np.std([r[metric] for r in rows], ddof=1))}
            for metric in METRICS
        }
    return output


def cluster_bootstrap(predictions, variants, reps=10000, seed=20261203):
    by_variant = {variant: {} for variant in variants}
    for row in predictions:
        by_variant[row["variant"]].setdefault(row["speaker_id"], []).append(row)
    speakers = sorted(by_variant[variants[0]])
    if any(set(by_variant[v]) != set(speakers) for v in variants):
        raise RuntimeError("Variant speaker sets differ")
    rng = np.random.default_rng(seed)
    samples = {v: {"balanced_accuracy": [], "roc_auc": []} for v in variants}
    deltas = {v: {"balanced_accuracy": [], "roc_auc": []} for v in variants[1:]}
    for _ in range(reps):
        chosen = rng.choice(speakers, size=len(speakers), replace=True)
        results = {}
        for variant in variants:
            rows = [row for speaker in chosen for row in by_variant[variant][speaker]]
            y = np.asarray([r["label"] for r in rows])
            p = np.asarray([r["probability_pd"] for r in rows])
            pred = np.asarray([r["predicted_label"] for r in rows])
            if len(np.unique(y)) < 2:
                continue
            results[variant] = {
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "roc_auc": roc_auc_score(y, p),
            }
            for metric in ("balanced_accuracy", "roc_auc"):
                samples[variant][metric].append(results[variant][metric])
        if len(results) == len(variants):
            for variant in variants[1:]:
                for metric in ("balanced_accuracy", "roc_auc"):
                    deltas[variant][metric].append(results[variant][metric] - results[variants[0]][metric])
    def interval(values):
        a = np.asarray(values)
        return {"mean": float(a.mean()), "ci95": [float(np.quantile(a, 0.025)),
                                                   float(np.quantile(a, 0.975))],
                "successful_replicates": int(len(a))}
    return {"estimates": {v: {m: interval(x) for m, x in metrics.items()}
                           for v, metrics in samples.items()},
            "delta_vs_fusion": {v: {m: interval(x) for m, x in metrics.items()}
                                for v, metrics in deltas.items()}}


def evaluate_fusion_subset(participants, labels, matrices, subset, subset_id, size_name):
    subset = np.asarray(sorted(subset), dtype=int)
    local_labels = labels[subset]
    local_matrices = {key: value[subset] for key, value in matrices.items()}
    indices = np.arange(len(subset))
    rows = []
    for seed in SEEDS:
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        all_y, all_prob, all_pred = [], [], []
        for fold, (fit, test) in enumerate(outer.split(indices, local_labels)):
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed * 100 + fold)
            inner_prob = np.full(len(fit), np.nan)
            for train_pos, valid_pos in inner.split(fit, local_labels[fit]):
                train, valid = fit[train_pos], fit[valid_pos]
                bundle = fit_bundle("fusion", local_matrices, local_labels, train, seed)
                inner_prob[valid_pos] = predict_bundle("fusion", bundle, local_matrices, valid)
            threshold = select_threshold(local_labels[fit], inner_prob)
            bundle = fit_bundle("fusion", local_matrices, local_labels, fit, seed)
            probability = predict_bundle("fusion", bundle, local_matrices, test)
            predicted = (probability >= threshold).astype(int)
            all_y.extend(local_labels[test]); all_prob.extend(probability); all_pred.extend(predicted)
        metrics = compute_metrics(np.asarray(all_y), np.asarray(all_prob), np.asarray(all_pred))
        rows.append({"size_group": size_name, "subset_id": subset_id, "seed": seed,
                     "speaker_ids": ";".join(participants[i]["speaker_id"] for i in subset), **metrics})
    return rows


def random_size_controls(participants, labels, matrices, subsets=50, seed=20261203):
    rng = np.random.default_rng(seed)
    hc = np.flatnonzero(labels == 0)
    pd = np.flatnonzero(labels == 1)
    rows = []
    for per_class, name in ((29, "n58_balanced"), (21, "n42_balanced")):
        for subset_id in range(1, subsets + 1):
            chosen = np.r_[rng.choice(hc, per_class, replace=False),
                           rng.choice(pd, per_class, replace=False)]
            rows.extend(evaluate_fusion_subset(participants, labels, matrices, chosen, subset_id, name))
            print(f"random-size {name} subset {subset_id}/{subsets}", flush=True)
    summary = {}
    for name in ("n58_balanced", "n42_balanced"):
        selected = [r for r in rows if r["size_group"] == name]
        subset_means = {}
        for subset_id in range(1, subsets + 1):
            current = [r for r in selected if r["subset_id"] == subset_id]
            subset_means[subset_id] = {metric: float(np.mean([r[metric] for r in current]))
                                       for metric in METRICS}
        summary[name] = {
            metric: {"mean_across_subsets": float(np.mean([x[metric] for x in subset_means.values()])),
                     "sd_across_subsets": float(np.std([x[metric] for x in subset_means.values()], ddof=1)),
                     "percentile95_across_subset_means": [
                         float(np.quantile([x[metric] for x in subset_means.values()], 0.025)),
                         float(np.quantile([x[metric] for x in subset_means.values()], 0.975)),
                     ]}
            for metric in METRICS
        }
    return rows, summary


def main():
    if OUTPUT.exists():
        raise RuntimeError(f"Output exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    protocol, participants, labels, matrices = load_data()
    seed_rows, predictions, selections = evaluate_variants(participants, labels, matrices)
    result = {
        "dataset": "NeuroVoz primary complete-task cohort",
        "evaluation": "20 x 5 outer x 4 inner speaker-level nested CV",
        "variants": list(VARIANTS),
        "summary": summarize(seed_rows),
        "test_used_for_selection": False,
        "linear_residualization_limitation": "Linear residualization cannot remove all nonlinear nuisance relationships available to an RBF-SVM.",
    }
    write_csv(OUTPUT / "seed_results.csv", seed_rows)
    write_csv(OUTPUT / "oof_predictions.csv", predictions)
    write_csv(OUTPUT / "fold_selections.csv", selections)
    bootstrap = cluster_bootstrap(predictions, VARIANTS)
    (OUTPUT / "cluster_bootstrap.json").write_text(json.dumps(bootstrap, indent=2), encoding="utf-8")

    subset_rows, subset_summary = random_size_controls(participants, labels, matrices)
    write_csv(OUTPUT / "random_size_control_seed_results.csv", subset_rows)
    (OUTPUT / "random_size_control_summary.json").write_text(
        json.dumps(subset_summary, indent=2), encoding="utf-8")
    result["random_size_control"] = subset_summary
    (OUTPUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
