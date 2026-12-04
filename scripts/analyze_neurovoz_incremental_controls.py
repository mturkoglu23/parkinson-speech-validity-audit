"""Participant-cluster bootstrap for incremental NeuroVoz nuisance controls."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "neurovoz_extended_validity_controls_v1"
VARIANTS = ("combined_nuisance_only", "combined_nuisance_plus_speech")


def main():
    with (RUN / "oof_predictions.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    groups = {variant: {} for variant in VARIANTS}
    for row in rows:
        if row["variant"] not in groups:
            continue
        groups[row["variant"]].setdefault(row["speaker_id"], []).append(row)
    speakers = sorted(groups[VARIANTS[0]])
    if any(set(groups[v]) != set(speakers) for v in VARIANTS):
        raise RuntimeError("Speaker mismatch")
    rng = np.random.default_rng(20261204)
    values = {"balanced_accuracy": [], "roc_auc": []}
    for _ in range(10000):
        chosen = rng.choice(speakers, size=len(speakers), replace=True)
        metrics = {}
        for variant in VARIANTS:
            selected = [row for speaker in chosen for row in groups[variant][speaker]]
            y = np.asarray([int(r["label"]) for r in selected])
            p = np.asarray([float(r["probability_pd"]) for r in selected])
            pred = np.asarray([int(r["predicted_label"]) for r in selected])
            metrics[variant] = {
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "roc_auc": roc_auc_score(y, p),
            }
        for metric in values:
            values[metric].append(metrics[VARIANTS[1]][metric] - metrics[VARIANTS[0]][metric])
    result = {"contrast": "combined_nuisance_plus_speech minus combined_nuisance_only",
              "replicates": 10000, "seed": 20261204}
    for metric, raw in values.items():
        a = np.asarray(raw)
        result[metric] = {"mean_difference": float(a.mean()),
                          "ci95": [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]}
    (RUN / "incremental_cluster_bootstrap.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
