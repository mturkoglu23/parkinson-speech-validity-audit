"""Participant-cluster bootstrap for NeuroVoz task-aware models."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "primary": ROOT / "runs/neurovoz_task_aware_fusion_v3",
    "matched2": ROOT / "runs/neurovoz_task_aware_fusion_matched2_v2",
}
BASELINE = "participant_mean_baseline"
REPLICATES = 10000
SEED = 20261203


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def by_speaker(rows):
    result = {}
    for row in rows:
        item = result.setdefault(row["speaker_id"], {"label": [], "probability": [], "prediction": []})
        item["label"].append(int(row["label"]))
        item["probability"].append(float(row["probability_pd"]))
        item["prediction"].append(int(row["predicted_label"]))
    return {speaker: {key: np.asarray(value) for key, value in item.items()}
            for speaker, item in result.items()}


def metric(data, sample):
    labels = np.concatenate([data[speaker]["label"] for speaker in sample])
    probability = np.concatenate([data[speaker]["probability"] for speaker in sample])
    prediction = np.concatenate([data[speaker]["prediction"] for speaker in sample])
    return np.asarray([balanced_accuracy_score(labels, prediction), roc_auc_score(labels, probability)])


def analyze(run, rng):
    rows = read_rows(run / "oof_predictions.csv")
    methods = sorted({row["method"] for row in rows})
    data = {method: by_speaker([row for row in rows if row["method"] == method]) for method in methods}
    speakers = np.asarray(sorted(data[BASELINE]))
    samples = [rng.choice(speakers, size=len(speakers), replace=True) for _ in range(REPLICATES)]
    observed = {method: metric(item, speakers) for method, item in data.items()}
    distributions = {}
    for method, item in data.items():
        print(f"{run.name}: bootstrap {method}", flush=True)
        distributions[method] = np.asarray([metric(item, sample) for sample in samples])
    result = {"participants": len(speakers), "replicates": REPLICATES, "methods": {}, "deltas": {}}
    for method in methods:
        values = distributions[method]
        result["methods"][method] = {
            "pooled_balanced_accuracy": float(observed[method][0]),
            "balanced_accuracy_95ci": [float(x) for x in np.quantile(values[:, 0], [0.025, 0.975])],
            "pooled_roc_auc": float(observed[method][1]),
            "roc_auc_95ci": [float(x) for x in np.quantile(values[:, 1], [0.025, 0.975])],
        }
        if method != BASELINE:
            delta = values - distributions[BASELINE]
            result["deltas"][method] = {
                "balanced_accuracy_delta": float(observed[method][0] - observed[BASELINE][0]),
                "balanced_accuracy_delta_95ci": [float(x) for x in np.quantile(delta[:, 0], [0.025, 0.975])],
                "roc_auc_delta": float(observed[method][1] - observed[BASELINE][1]),
                "roc_auc_delta_95ci": [float(x) for x in np.quantile(delta[:, 1], [0.025, 0.975])],
            }
    return result


def main():
    rng = np.random.default_rng(SEED)
    result = {"seed": SEED, "unit": "participant cluster; 20 repeated OOF predictions retained", "cohorts": {}}
    for name, run in RUNS.items():
        result["cohorts"][name] = analyze(run, rng)
    output = ROOT / "runs/neurovoz_task_aware_bootstrap_v2.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
