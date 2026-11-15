"""Append participant-cluster bootstrap intervals to the nested family-selection run."""

import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_selected_bootstrap_ci import bootstrap


run = ROOT / "runs" / "nested_family_selection_mdvr_v1"
with (run / "oof_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    row["label"] = int(row["label"])
    row["predicted_label"] = int(row["predicted_label"])
    row["probability_pd"] = float(row["probability_pd"])

results_path = run / "results.json"
results = json.loads(results_path.read_text(encoding="utf-8"))
results["participant_cluster_bootstrap_95_ci"] = bootstrap(rows, 10000, 20261115)
results["bootstrap_seed"] = 20261115
results["bootstrap_replicates_requested"] = 10000
results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results["participant_cluster_bootstrap_95_ci"], indent=2))
