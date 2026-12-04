"""Paired participant-cluster bootstrap for the guarded-fusion pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
PILOT_RUN = ROOT / "runs/neurovoz_consistency_guarded_fusion_pilot_v1"
FULL_RUN = ROOT / "runs/neurovoz_consistency_guarded_fusion_full_v1"
BASELINE = "participant_mean_baseline"
GUARDED = "fixed_consistency_guarded_fusion"
SEED = 20261203
REPLICATES = 10000


def score(frame):
    return {
        "balanced_accuracy": float(balanced_accuracy_score(
            frame["label"], frame["predicted_label"]
        )),
        "roc_auc": float(roc_auc_score(frame["label"], frame["probability_pd"])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    arguments = parser.parse_args()
    run = PILOT_RUN if arguments.mode == "pilot" else FULL_RUN
    repeats = 5 if arguments.mode == "pilot" else 20
    frame = pd.read_csv(run / "oof_predictions.csv")
    if len(frame) != 94 * repeats * 2:
        raise RuntimeError(f"Unexpected prediction count: {len(frame)}")
    key_counts = frame.groupby(["method", "repeat", "speaker_id"]).size()
    if not (key_counts == 1).all():
        raise RuntimeError("Prediction keys are not unique")
    label_counts = frame.groupby("speaker_id")["label"].nunique()
    if not (label_counts == 1).all():
        raise RuntimeError("Inconsistent participant labels")

    speakers = np.asarray(sorted(frame["speaker_id"].unique()))
    observed = {method: score(frame[frame["method"] == method])
                for method in (BASELINE, GUARDED)}
    observed_delta = {metric: observed[GUARDED][metric] - observed[BASELINE][metric]
                      for metric in ("balanced_accuracy", "roc_auc")}

    labels_by_speaker = (
        frame.drop_duplicates("speaker_id").set_index("speaker_id").loc[speakers, "label"]
        .to_numpy(dtype=int)
    )
    arrays = {}
    for method in (BASELINE, GUARDED):
        ordered = (frame[frame["method"] == method]
                   .set_index(["speaker_id", "repeat"]).sort_index())
        arrays[method] = {
            "probability": ordered["probability_pd"].to_numpy().reshape(len(speakers), repeats),
            "prediction": ordered["predicted_label"].to_numpy().reshape(len(speakers), repeats),
        }

    rng = np.random.default_rng(SEED)
    deltas = {"balanced_accuracy": np.empty(REPLICATES),
              "roc_auc": np.empty(REPLICATES)}
    for replicate in range(REPLICATES):
        sampled = rng.choice(speakers, size=len(speakers), replace=True)
        sampled_position = np.searchsorted(speakers, sampled)
        sampled_labels = np.repeat(labels_by_speaker[sampled_position], repeats)
        method_scores = {}
        for method in (BASELINE, GUARDED):
            probability = arrays[method]["probability"][sampled_position].reshape(-1)
            prediction = arrays[method]["prediction"][sampled_position].reshape(-1)
            sensitivity = float(prediction[sampled_labels == 1].mean())
            specificity = float((1 - prediction[sampled_labels == 0]).mean())
            method_scores[method] = {
                "balanced_accuracy": (sensitivity + specificity) / 2.0,
                "roc_auc": float(roc_auc_score(sampled_labels, probability)),
            }
        for metric in deltas:
            deltas[metric][replicate] = (
                method_scores[GUARDED][metric] - method_scores[BASELINE][metric]
            )

    result = {
        "valid": True,
        "participants": int(len(speakers)),
        "repeats": repeats,
        "prediction_rows": int(len(frame)),
        "bootstrap_seed": SEED,
        "bootstrap_replicates": REPLICATES,
        "resampling_unit": f"participant; all {repeats} repeat predictions retained together",
        "observed_pooled": observed,
        "paired_delta_guarded_minus_baseline": {
            metric: {
                "observed": float(observed_delta[metric]),
                "ci95": [float(value) for value in np.quantile(deltas[metric], [0.025, 0.975])],
                "probability_delta_gt_zero": float(np.mean(deltas[metric] > 0)),
            }
            for metric in deltas
        },
        "test_used_for_selection": False,
    }
    (run / "paired_cluster_bootstrap.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
