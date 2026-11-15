"""Fold-local targeted residualization sensitivity analyses for Italian B1."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_italian_b1_confound_control import (fit_drift, fit_gtcc, fit_residualizer,
                                                nuisance_matrix, predict_drift,
                                                transform_residualizer)
from train_italian_b1_nested_fusion import choose_fusion, load_features, metrics


VARIANTS = {
    "zero_fraction_only": [3],
    "peak_and_zero": [2, 3],
    "duration_and_energy": [0, 1],
    "all_four": [0, 1, 2, 3],
}


def run_variant(name, columns, protocol, cfg, ssl, egemaps, conventional, labels, nuisance):
    q = nuisance[:, columns]
    predictions = []
    fold_selections = []
    for split in protocol["folds"]:
        fold = split["fold"]
        fit = np.asarray(split["fit"])
        test = np.asarray(split["test"])
        inner = StratifiedKFold(n_splits=cfg["inner_folds"], shuffle=True,
                               random_state=cfg["seed"] * 100 + fold)
        inner_cross = np.full(len(fit), np.nan)
        inner_conventional = np.full(len(fit), np.nan)
        for train_position, valid_position in inner.split(fit, labels[fit]):
            train = fit[train_position]
            valid = fit[valid_position]
            ssl_residualizer = fit_residualizer(ssl, q, train)
            eg_residualizer = fit_residualizer(egemaps, q, train)
            conventional_residualizer = fit_residualizer(conventional, q, train)
            cross_model = fit_drift(
                transform_residualizer(ssl, q, train, ssl_residualizer),
                transform_residualizer(egemaps, q, train, eg_residualizer),
                labels[train], cfg,
            )
            conventional_model = fit_gtcc(
                transform_residualizer(conventional, q, train, conventional_residualizer),
                labels[train], cfg,
            )
            inner_cross[valid_position] = predict_drift(
                cross_model,
                transform_residualizer(ssl, q, valid, ssl_residualizer),
                transform_residualizer(egemaps, q, valid, eg_residualizer),
            )
            inner_conventional[valid_position] = conventional_model.predict_proba(
                transform_residualizer(conventional, q, valid, conventional_residualizer)
            )[:, 1]
        selected, _ = choose_fusion(labels[fit], inner_cross, inner_conventional, cfg)
        ssl_residualizer = fit_residualizer(ssl, q, fit)
        eg_residualizer = fit_residualizer(egemaps, q, fit)
        conventional_residualizer = fit_residualizer(conventional, q, fit)
        cross_model = fit_drift(
            transform_residualizer(ssl, q, fit, ssl_residualizer),
            transform_residualizer(egemaps, q, fit, eg_residualizer),
            labels[fit], cfg,
        )
        conventional_model = fit_gtcc(
            transform_residualizer(conventional, q, fit, conventional_residualizer),
            labels[fit], cfg,
        )
        cross_probability = predict_drift(
            cross_model,
            transform_residualizer(ssl, q, test, ssl_residualizer),
            transform_residualizer(egemaps, q, test, eg_residualizer),
        )
        conventional_probability = conventional_model.predict_proba(
            transform_residualizer(conventional, q, test, conventional_residualizer)
        )[:, 1]
        probability = (selected["weight"] * cross_probability +
                       (1.0 - selected["weight"]) * conventional_probability)
        prediction = probability >= selected["threshold"]
        fold_selections.append({"fold": int(fold), **selected})
        for index, prob, pred in zip(test, probability, prediction):
            predictions.append({
                "variant": name,
                "fold": int(fold),
                "speaker_id": protocol["rows"][int(index)]["global_speaker_id"],
                "label": int(labels[index]),
                "probability_pd": float(prob),
                "predicted_label": int(pred),
                "selected_weight": selected["weight"],
                "selected_threshold": selected["threshold"],
            })
    y = np.asarray([row["label"] for row in predictions])
    probability = np.asarray([row["probability_pd"] for row in predictions])
    prediction = np.asarray([row["predicted_label"] for row in predictions])
    return metrics(y, probability, prediction), predictions, fold_selections


def main():
    source_run = ROOT / "runs/italian_b1_confound_control_v2"
    protocol = json.loads((source_run / "protocol.json").read_text(encoding="utf-8"))
    cfg = protocol["config"]
    ssl, egemaps, conventional = load_features(protocol, ROOT / cfg["source_features"])
    labels = np.asarray([int(row["label"] == "PD") for row in protocol["rows"]])
    nuisance = nuisance_matrix(protocol["rows"])
    output_dir = ROOT / "runs/italian_b1_targeted_residualization_v1"
    output_dir.mkdir(parents=True, exist_ok=False)
    results = {}
    selections = {}
    for name, columns in VARIANTS.items():
        result, predictions, fold_selections = run_variant(
            name, columns, protocol, cfg, ssl, egemaps, conventional, labels, nuisance
        )
        results[name] = result
        selections[name] = fold_selections
        with (output_dir / f"predictions_{name}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=predictions[0].keys())
            writer.writeheader()
            writer.writerows(predictions)
        print(name, json.dumps(result), flush=True)
    metadata = {
        "analysis_type": "post-hoc targeted residualization sensitivity analysis",
        "nuisance_order": ["log_duration", "log_rms", "log_peak_abs", "zero_fraction"],
        "variants": VARIANTS,
        "fold_local": True,
        "test_used_for_selection": False,
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output_dir / "fold_selections.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    (output_dir / "protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
