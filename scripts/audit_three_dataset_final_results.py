"""Audit and consolidate the locked final results for three Parkinson datasets."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
VARIANT = "three_layer_means_plus_egemaps"
METRICS = ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1", "roc_auc")


DATASETS = {
    "MDVR-KCL": {
        "summary": ROOT / "runs/repeated_nested_cv_mdvr_v2/summary.json",
        "seed_results": ROOT / "runs/repeated_nested_cv_mdvr_v2/seed_results.csv",
        "oof": ROOT / "runs/selected_participant_bootstrap_mdvr_v1/pooled_oof_predictions.csv",
        "bootstrap": ROOT / "runs/selected_participant_bootstrap_mdvr_v1/results.json",
        "protocol": ROOT / "runs/nested_drift_gtcc_late_fusion_mdvr_reading_v1/protocol.json",
        "language": "English",
        "task": "Reading",
        "expected": {"participants": 37, "PD": 16, "HC": 21, "rows": 740},
        "caution": "Small cohort; repeated CV estimates split variability, not external validity.",
    },
    "Italian PVS": {
        "summary": ROOT / "runs/repeated_nested_cv_italian_v2/summary.json",
        "seed_results": ROOT / "runs/repeated_nested_cv_italian_v2/seed_results.csv",
        "oof": ROOT / "runs/selected_participant_bootstrap_italian_v1/pooled_oof_predictions.csv",
        "bootstrap": ROOT / "runs/selected_participant_bootstrap_italian_v1/results.json",
        "protocol": ROOT / "runs/nested_drift_gtcc_fusion_italian_b1_16k_v1/protocol.json",
        "language": "Italian",
        "task": "B1 reading",
        "expected": {"participants": 39, "PD": 18, "HC": 21, "rows": 780},
        "caution": "Near-ceiling result; strong cohort/acquisition-chain separation limits disease-specific interpretation.",
    },
    "NeuroVoz": {
        "summary": ROOT / "runs/neurovoz_selected_primary_v1/results.json",
        "seed_results": ROOT / "runs/neurovoz_selected_primary_v1/seed_results.csv",
        "oof": ROOT / "runs/neurovoz_selected_primary_v1/oof_predictions.csv",
        "bootstrap": ROOT / "runs/neurovoz_selected_primary_v1/results.json",
        "protocol": ROOT / "runs/neurovoz_lr_selected_model_v1/protocol.json",
        "language": "Castilian Spanish",
        "task": "16 listen-and-repeat sentences",
        "expected": {"participants": 94, "PD": 48, "HC": 46, "rows": 1880},
        "caution": "Age imbalance and technical signal remain; matched/residualized performance is lower.",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(labels, probabilities, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }


def expected_summary(name, path):
    result = json.loads(path.read_text(encoding="utf-8"))
    if name == "NeuroVoz":
        return result["summary"]
    return result[VARIANT]


def bootstrap_intervals(name, path):
    result = json.loads(path.read_text(encoding="utf-8"))
    if name == "NeuroVoz":
        block = result["participant_cluster_bootstrap"]
        return {
            "balanced_accuracy": block["balanced_accuracy_95ci"],
            "roc_auc": block["roc_auc_95ci"],
            "replicates": block["replicates"],
        }
    block = result["participant_cluster_bootstrap_95_ci"]
    return {
        "balanced_accuracy": [block["balanced_accuracy"]["lower_2_5"],
                              block["balanced_accuracy"]["upper_97_5"]],
        "roc_auc": [block["roc_auc"]["lower_2_5"], block["roc_auc"]["upper_97_5"]],
        "replicates": block["successful_replicates"],
    }


def protocol_counts(name, path):
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if name == "NeuroVoz":
        rows = [row for row in protocol["participants"] if row["primary_complete_case"]]
    else:
        rows = protocol["rows"]
    labels = [row["label"] for row in rows]
    return {"participants": len(rows), "PD": labels.count("PD"), "HC": labels.count("HC")}


def main():
    REPORTS.mkdir(exist_ok=True)
    audit, comparison_rows = {}, []
    for name, config in DATASETS.items():
        for key in ("summary", "seed_results", "oof", "bootstrap", "protocol"):
            if not config[key].is_file():
                raise FileNotFoundError(config[key])
        expected = expected_summary(name, config["summary"])
        seed_frame = pd.read_csv(config["seed_results"])
        if name != "NeuroVoz":
            seed_frame = seed_frame[seed_frame["variant"] == VARIANT]
        if len(seed_frame) != 20 or sorted(seed_frame["seed"].tolist()) != list(range(1001, 1021)):
            raise RuntimeError(f"Seed coverage failure: {name}")

        oof = pd.read_csv(config["oof"])
        seed_column = "seed" if "seed" in oof.columns else "split_seed"
        if len(oof) != config["expected"]["rows"]:
            raise RuntimeError(f"OOF row count failure: {name}")
        if oof.isna().any().any():
            optional = [column for column in ("selected_weight",) if column in oof.columns]
            if oof.drop(columns=optional).isna().any().any():
                raise RuntimeError(f"Missing OOF values: {name}")
        if oof.duplicated([seed_column, "speaker_id"]).any():
            raise RuntimeError(f"Duplicate OOF speaker/repeat key: {name}")
        if oof["speaker_id"].nunique() != config["expected"]["participants"]:
            raise RuntimeError(f"OOF participant coverage failure: {name}")

        recomputed_rows = []
        for seed, group in oof.groupby(seed_column):
            recomputed_rows.append({"seed": int(seed), **metrics(
                group["label"].to_numpy(int), group["probability_pd"].to_numpy(float),
                group["predicted_label"].to_numpy(int),
            )})
        recomputed = pd.DataFrame(recomputed_rows).sort_values("seed")
        seed_frame = seed_frame.sort_values("seed")
        max_metric_error = 0.0
        for metric in METRICS:
            max_metric_error = max(max_metric_error, float(np.max(np.abs(
                recomputed[metric].to_numpy() - seed_frame[metric].to_numpy()
            ))))
            mean = float(recomputed[metric].mean())
            sd = float(recomputed[metric].std(ddof=1))
            if not np.isclose(mean, expected[metric]["mean"], atol=1e-12):
                raise RuntimeError(f"Mean mismatch: {name} {metric}")
            if not np.isclose(sd, expected[metric]["sd"], atol=1e-12):
                raise RuntimeError(f"SD mismatch: {name} {metric}")
        if max_metric_error > 1e-12:
            raise RuntimeError(f"Saved/recomputed metric mismatch: {name}")

        counts = protocol_counts(name, config["protocol"])
        if counts != config["expected"] | {}:
            expected_counts = {key: config["expected"][key] for key in ("participants", "PD", "HC")}
            if counts != expected_counts:
                raise RuntimeError(f"Protocol class count mismatch: {name}: {counts}")
        intervals = bootstrap_intervals(name, config["bootstrap"])
        if intervals["replicates"] != 10000:
            raise RuntimeError(f"Bootstrap replicate mismatch: {name}")

        hashes = {key: sha256(config[key]) for key in ("summary", "seed_results", "oof", "bootstrap", "protocol")}
        audit[name] = {
            "valid": True, "variant": VARIANT, "counts": counts,
            "seeds": [1001, 1020], "outer_folds": 5, "inner_folds": 4,
            "oof_rows": int(len(oof)), "duplicate_speaker_seed_keys": 0,
            "max_saved_vs_recomputed_metric_error": max_metric_error,
            "bootstrap": intervals, "hashes_sha256": hashes,
            "caution": config["caution"],
        }
        row = {
            "dataset": name, "language": config["language"], "task": config["task"],
            "participants": counts["participants"], "pd": counts["PD"], "hc": counts["HC"],
            "model": "Wav2Vec2 layers 1/6/11 means + eGeMAPSv02 + fold-local ANOVA + RBF-SVM",
            "evaluation": "20x repeated 5-fold outer / 4-fold inner speaker-level nested CV",
        }
        for metric in METRICS:
            row[f"{metric}_mean"] = expected[metric]["mean"]
            row[f"{metric}_sd"] = expected[metric]["sd"]
        row.update({
            "balanced_accuracy_ci95_low": intervals["balanced_accuracy"][0],
            "balanced_accuracy_ci95_high": intervals["balanced_accuracy"][1],
            "roc_auc_ci95_low": intervals["roc_auc"][0],
            "roc_auc_ci95_high": intervals["roc_auc"][1],
            "interpretation_caution": config["caution"],
        })
        comparison_rows.append(row)

    audit["global"] = {
        "valid": True,
        "same_model_family_all_datasets": True,
        "speaker_independent_all_datasets": True,
        "test_used_for_selection": False,
        "direct_cross_dataset_ranking_permitted": False,
        "reason": "Languages, tasks, cohorts, recording chains, and acquisition protocols differ.",
    }
    (REPORTS / "three_dataset_final_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (REPORTS / "three_dataset_final_comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=comparison_rows[0].keys())
        writer.writeheader(); writer.writerows(comparison_rows)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
