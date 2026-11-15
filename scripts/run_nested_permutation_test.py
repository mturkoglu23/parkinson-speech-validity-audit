"""Permutation test for the complete nested pipeline on cached participant features."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_matched_representation_ablation import load_dataset, run_variant


PERMUTATIONS = 1000
SEED = 20261114
VARIANTS = ("three_layer_means_plus_egemaps",)


def outer_splits(labels, seed):
    indices = np.arange(len(labels))
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return [(fold, fit, test) for fold, (fit, test) in enumerate(splitter.split(indices, labels))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("italian", "italian_vad", "mdvr"), required=True)
    parser.add_argument("--version", default="v2")
    args = parser.parse_args()
    protocol, labels, matrices, _ = load_dataset(args.dataset)
    output_dir = ROOT / f"runs/nested_permutation_{args.dataset}_{args.version}"
    output_dir.mkdir(parents=True, exist_ok=False)

    observed = {}
    observed_outer = outer_splits(labels, 42)
    for variant in VARIANTS:
        result, _, _ = run_variant(variant, protocol, labels, matrices, observed_outer, 42)
        observed[variant] = {
            "balanced_accuracy": result["balanced_accuracy"],
            "roc_auc": result["roc_auc"],
        }

    rng = np.random.default_rng(SEED)
    null_rows = []
    for permutation in range(1, PERMUTATIONS + 1):
        permuted = rng.permutation(labels)
        outer = outer_splits(permuted, 42)
        for variant in VARIANTS:
            result, _, _ = run_variant(variant, protocol, permuted, matrices, outer, 42)
            null_rows.append({
                "permutation": permutation,
                "variant": variant,
                "balanced_accuracy": result["balanced_accuracy"],
                "roc_auc": result["roc_auc"],
            })
        if permutation % 50 == 0:
            print(f"{args.dataset}: completed {permutation}/{PERMUTATIONS} permutations", flush=True)

    results = {}
    for variant in VARIANTS:
        selected = [row for row in null_rows if row["variant"] == variant]
        results[variant] = {}
        for metric in ("balanced_accuracy", "roc_auc"):
            null = np.asarray([row[metric] for row in selected], dtype=float)
            value = observed[variant][metric]
            results[variant][metric] = {
                "observed": float(value),
                "null_mean": float(null.mean()),
                "null_sd": float(null.std(ddof=1)),
                "null_95th_percentile": float(np.quantile(null, 0.95)),
                "permutation_p_one_sided": float((1 + np.sum(null >= value)) / (PERMUTATIONS + 1)),
            }
    with (output_dir / "null_distribution.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=null_rows[0].keys())
        writer.writeheader()
        writer.writerows(null_rows)
    protocol_output = {
        "dataset": args.dataset,
        "permutations": PERMUTATIONS,
        "permutation_seed": SEED,
        "outer_split_seed": 42,
        "variants": list(VARIANTS),
        "pipeline_scope": "feature selection, scaling, SVM fitting, threshold selection and fusion-weight selection are repeated after label permutation",
        "p_value": "one-sided add-one estimate",
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output_dir / "protocol.json").write_text(json.dumps(protocol_output, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
