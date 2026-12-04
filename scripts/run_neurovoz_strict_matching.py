"""Strict age/sex-matched NeuroVoz sensitivity analysis (two-year caliper)."""

import json
from pathlib import Path

import numpy as np

import run_neurovoz_critical_controls as controls


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/neurovoz_age_sex_matched_caliper2_v2"


def main():
    if OUTPUT.exists():
        raise RuntimeError(f"Output already exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    _, participants, labels, matrices = controls.load_data()
    matched = controls.matched_indices(participants, labels, caliper=2.0)
    subset_participants = [participants[i] for i in matched]
    subset_labels = labels[matched]
    subset_matrices = {key: value[matched] for key, value in matrices.items()}
    seed_rows, predictions, selections = controls.evaluate(
        "age_sex_matched_caliper2", subset_participants, subset_labels,
        subset_matrices, variants=("fusion", "metadata_only", "technical_only"),
    )
    controls.write_csv(OUTPUT / "seed_results.csv", seed_rows)
    controls.write_csv(OUTPUT / "oof_predictions.csv", predictions)
    controls.write_csv(OUTPUT / "fold_selections.csv", selections)
    ages = subset_matrices["metadata"][:, 0]
    result = {
        "n": int(len(matched)), "hc": int((subset_labels == 0).sum()),
        "pd": int((subset_labels == 1).sum()), "age_caliper_years": 2.0,
        "matching": "one-to-one optimal assignment within exact sex strata",
        "age_hc_mean": float(ages[subset_labels == 0].mean()),
        "age_pd_mean": float(ages[subset_labels == 1].mean()),
        "age_smd_pd_minus_hc": controls.smd(ages, subset_labels),
        "sex1_hc_fraction": float(subset_matrices["metadata"][subset_labels == 0, 1].mean()),
        "sex1_pd_fraction": float(subset_matrices["metadata"][subset_labels == 1, 1].mean()),
        "summary": controls.summarize(seed_rows)[0],
        "test_used_for_selection": False,
    }
    (OUTPUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
