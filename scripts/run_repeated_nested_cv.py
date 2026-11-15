"""Repeat the complete nested evaluation over 20 independently generated outer splits."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_matched_representation_ablation import VARIANTS, load_dataset, run_variant


SEEDS = tuple(range(1001, 1021))
METRICS = ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1", "roc_auc")


def summarize(rows):
    output = {}
    for variant in VARIANTS:
        selected = [row for row in rows if row["variant"] == variant]
        output[variant] = {}
        for metric in METRICS:
            values = np.asarray([row[metric] for row in selected], dtype=float)
            output[variant][metric] = {
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "median": float(np.median(values)),
                "min": float(values.min()),
                "max": float(values.max()),
                "q1": float(np.quantile(values, 0.25)),
                "q3": float(np.quantile(values, 0.75)),
            }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("italian", "italian_vad", "mdvr"), required=True)
    parser.add_argument("--version", default="v2")
    args = parser.parse_args()
    protocol, labels, matrices, _ = load_dataset(args.dataset)
    output_dir = ROOT / f"runs/repeated_nested_cv_{args.dataset}_{args.version}"
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for repeat_index, seed in enumerate(SEEDS, start=1):
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        outer = []
        all_indices = np.arange(len(labels))
        for fold, (fit, test) in enumerate(splitter.split(all_indices, labels)):
            outer.append((fold, fit, test))
        for variant in VARIANTS:
            result, _, _ = run_variant(variant, protocol, labels, matrices, outer, seed)
            rows.append({"repeat": repeat_index, "seed": seed, "variant": variant,
                         **{metric: result[metric] for metric in METRICS}})
        print(f"{args.dataset}: completed repeat {repeat_index}/{len(SEEDS)}", flush=True)
    with (output_dir / "seed_results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    protocol_output = {
        "dataset": args.dataset,
        "seeds": list(SEEDS),
        "outer_folds": 5,
        "inner_folds": 4,
        "variants": list(VARIANTS),
        "selection": "all selectors, scalers, classifiers, thresholds and fusion weights refitted inside each repeat",
        "limitation": "Repeated nested CV measures split variability but does not erase prior model-family development on these corpora.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "protocol.json").write_text(json.dumps(protocol_output, indent=2), encoding="utf-8")
    print(json.dumps({variant: {"balanced_accuracy": summary[variant]["balanced_accuracy"],
                                "roc_auc": summary[variant]["roc_auc"]}
                      for variant in VARIANTS}, indent=2))


if __name__ == "__main__":
    main()
