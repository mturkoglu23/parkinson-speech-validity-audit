"""Participant-cluster bootstrap intervals for the selected representation.

The selected representation is refitted in every outer fold for the same 20 split
seeds used in the repeated nested-CV analysis. Bootstrap sampling is performed over
participants; all 20 out-of-fold predictions belonging to a sampled participant are
carried together.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_matched_representation_ablation import load_dataset, run_variant


SEEDS = tuple(range(1001, 1021))
VARIANT = "three_layer_means_plus_egemaps"


def bootstrap(rows, replicates, seed):
    speakers = sorted({row["speaker_id"] for row in rows})
    by_speaker = {speaker: [row for row in rows if row["speaker_id"] == speaker]
                  for speaker in speakers}
    rng = np.random.default_rng(seed)
    ba_values, auc_values = [], []
    for _ in range(replicates):
        sampled = rng.choice(speakers, size=len(speakers), replace=True)
        selected = [row for speaker in sampled for row in by_speaker[speaker]]
        labels = np.asarray([row["label"] for row in selected])
        if len(np.unique(labels)) < 2:
            continue
        predictions = np.asarray([row["predicted_label"] for row in selected])
        probabilities = np.asarray([row["probability_pd"] for row in selected])
        ba_values.append(balanced_accuracy_score(labels, predictions))
        auc_values.append(roc_auc_score(labels, probabilities))
    def interval(values):
        values = np.asarray(values)
        return {"lower_2_5": float(np.quantile(values, 0.025)),
                "median": float(np.median(values)),
                "upper_97_5": float(np.quantile(values, 0.975))}
    return {"balanced_accuracy": interval(ba_values), "roc_auc": interval(auc_values),
            "successful_replicates": len(ba_values)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("italian", "mdvr"), required=True)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261115)
    args = parser.parse_args()
    protocol, labels, matrices, _ = load_dataset(args.dataset)
    rows = []
    all_indices = np.arange(len(labels))
    seed_metrics = []
    for repeat, split_seed in enumerate(SEEDS, start=1):
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=split_seed)
        outer = [(fold, fit, test) for fold, (fit, test)
                 in enumerate(splitter.split(all_indices, labels))]
        result, predictions, _ = run_variant(VARIANT, protocol, labels, matrices, outer, split_seed)
        seed_metrics.append({"repeat": repeat, "split_seed": split_seed,
                             "balanced_accuracy": result["balanced_accuracy"],
                             "roc_auc": result["roc_auc"]})
        for prediction in predictions:
            rows.append({"repeat": repeat, "split_seed": split_seed, **prediction})
        print(f"{args.dataset}: completed {repeat}/{len(SEEDS)}", flush=True)

    output = ROOT / "runs" / f"selected_participant_bootstrap_{args.dataset}_v1"
    output.mkdir(parents=True, exist_ok=False)
    with (output / "pooled_oof_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    with (output / "seed_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=seed_metrics[0].keys())
        writer.writeheader(); writer.writerows(seed_metrics)

    labels_pooled = np.asarray([row["label"] for row in rows])
    predictions_pooled = np.asarray([row["predicted_label"] for row in rows])
    probabilities_pooled = np.asarray([row["probability_pd"] for row in rows])
    results = {
        "dataset": args.dataset,
        "variant": VARIANT,
        "participants": len(set(row["speaker_id"] for row in rows)),
        "split_seeds": list(SEEDS),
        "pooled_oof_rows": len(rows),
        "point_estimates": {
            "balanced_accuracy": float(balanced_accuracy_score(labels_pooled, predictions_pooled)),
            "roc_auc": float(roc_auc_score(labels_pooled, probabilities_pooled)),
        },
        "participant_cluster_bootstrap_95_ci": bootstrap(rows, args.replicates, args.bootstrap_seed),
        "bootstrap_replicates_requested": args.replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "note": "All repeated-CV OOF predictions for a resampled participant are carried together.",
    }
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
