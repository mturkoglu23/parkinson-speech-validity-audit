"""Participant-clustered bootstrap comparison for NeuroVoz critical controls."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/neurovoz_critical_controls_v1"
REPLICATES = 10000
SEED = 20261202


def read_rows():
    with (RUN / "oof_predictions.csv").open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def arrays_by_speaker(rows):
    result = {}
    for row in rows:
        speaker = row["speaker_id"]
        result.setdefault(speaker, {"label": [], "probability": [], "prediction": []})
        result[speaker]["label"].append(int(row["label"]))
        result[speaker]["probability"].append(float(row["probability_pd"]))
        result[speaker]["prediction"].append(int(row["predicted_label"]))
    return {speaker: {key: np.asarray(value) for key, value in data.items()}
            for speaker, data in result.items()}


def metric(data, sampled):
    labels = np.concatenate([data[speaker]["label"] for speaker in sampled])
    probabilities = np.concatenate([data[speaker]["probability"] for speaker in sampled])
    predictions = np.concatenate([data[speaker]["prediction"] for speaker in sampled])
    return (balanced_accuracy_score(labels, predictions), roc_auc_score(labels, probabilities))


def main():
    rows = [row for row in read_rows() if row["analysis"] == "primary"]
    variants = sorted({row["variant"] for row in rows})
    data = {variant: arrays_by_speaker([row for row in rows if row["variant"] == variant])
            for variant in variants}
    speakers = np.asarray(sorted(data["fusion"]))
    if any(set(item) != set(speakers) for item in data.values()):
        raise RuntimeError("Variant speaker sets differ")
    rng = np.random.default_rng(SEED)
    samples = [rng.choice(speakers, size=len(speakers), replace=True) for _ in range(REPLICATES)]
    observed = {variant: metric(item, speakers) for variant, item in data.items()}
    distributions = {variant: np.asarray([metric(item, sample) for sample in samples])
                     for variant, item in data.items()}
    result = {
        "seed": SEED, "replicates": REPLICATES,
        "unit": "participant cluster; all 20 repeated OOF predictions retained together",
        "variants": {}, "paired_differences_vs_fusion": {},
    }
    for variant in variants:
        values = distributions[variant]
        result["variants"][variant] = {
            "pooled_balanced_accuracy": float(observed[variant][0]),
            "balanced_accuracy_95ci": [float(x) for x in np.quantile(values[:, 0], [0.025, 0.975])],
            "pooled_roc_auc": float(observed[variant][1]),
            "roc_auc_95ci": [float(x) for x in np.quantile(values[:, 1], [0.025, 0.975])],
        }
        if variant != "fusion":
            delta = distributions["fusion"] - values
            result["paired_differences_vs_fusion"][variant] = {
                "balanced_accuracy_delta": float(observed["fusion"][0] - observed[variant][0]),
                "balanced_accuracy_delta_95ci": [float(x) for x in np.quantile(delta[:, 0], [0.025, 0.975])],
                "roc_auc_delta": float(observed["fusion"][1] - observed[variant][1]),
                "roc_auc_delta_95ci": [float(x) for x in np.quantile(delta[:, 1], [0.025, 0.975])],
            }
    (RUN / "cluster_bootstrap.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
