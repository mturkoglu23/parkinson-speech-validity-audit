"""Freeze the NeuroVoz listen-and-repeat cohorts before feature extraction."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "neurovoz_lr_selected_model.json"
EXPECTED_TASKS = {
    "ABLANDADA", "ACAMPADA", "BARBAS", "BURRO", "CALLE", "CARMEN",
    "DIABLO", "GANGA", "MANGA", "PAN_VINO", "PATATA_BLANDA", "PERRO",
    "PETACA_BLANCA", "PIDIO", "SOMBRA", "TOMAS",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def truthy(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest_path = ROOT / config["manifest"]
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))

    selected = [
        row for row in manifest
        if truthy(row["metadata_match"])
        and row["task_family"] == config["task_family"]
        and float(row["duration_seconds"]) >= config["minimum_duration_seconds"]
        and not row["issues"].startswith("decode_error")
    ]
    grouped = defaultdict(list)
    for row in selected:
        grouped[row["global_speaker_id"]].append(row)

    participants = []
    for global_id, records in sorted(grouped.items()):
        labels = {row["label"] for row in records}
        tasks = {row["task"] for row in records}
        if len(labels) != 1:
            raise RuntimeError(f"Conflicting labels for {global_id}: {labels}")
        if len(tasks) != len(records):
            raise RuntimeError(f"Duplicate LR task for {global_id}")
        unknown = tasks - EXPECTED_TASKS
        if unknown:
            raise RuntimeError(f"Unexpected tasks for {global_id}: {unknown}")
        records = sorted(records, key=lambda row: row["task"])
        participants.append({
            "global_speaker_id": global_id,
            "speaker_id": records[0]["speaker_id"],
            "label": records[0]["label"],
            "age": records[0]["age"],
            "sex": records[0]["sex"],
            "medication_status": str(records[0]["medication_status"]).strip(),
            "valid_lr_recordings": len(records),
            "primary_complete_case": tasks == EXPECTED_TASKS,
            "recordings": [
                {
                    "task": row["task"],
                    "relative_path": row["relative_path"],
                    "sha256": row["sha256"],
                    "duration_seconds": float(row["duration_seconds"]),
                }
                for row in records
            ],
        })

    primary = [row for row in participants if row["primary_complete_case"]]
    if Counter(row["label"] for row in primary) != Counter({"PD": 48, "HC": 46}):
        raise RuntimeError("Primary cohort differs from the audited 46 HC / 48 PD freeze")
    if Counter(row["label"] for row in participants) != Counter({"HC": 55, "PD": 52}):
        raise RuntimeError("Sensitivity cohort differs from the audited 55 HC / 52 PD freeze")

    output_dir = ROOT / "runs" / config["experiment"]
    output_dir.mkdir(parents=True, exist_ok=False)
    protocol = {
        "config": config,
        "config_sha256": sha256(CONFIG_PATH),
        "manifest_sha256": sha256(manifest_path),
        "expected_lr_tasks": sorted(EXPECTED_TASKS),
        "participants": participants,
        "cohort_counts": {
            "primary_complete_case": {
                "participants": len(primary),
                "classes": dict(Counter(row["label"] for row in primary)),
            },
            "available_case_sensitivity": {
                "participants": len(participants),
                "classes": dict(Counter(row["label"] for row in participants)),
            },
        },
        "labels_used_during_feature_extraction": False,
        "split_unit": "participant",
        "recording_level_split_forbidden": True,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(protocol["cohort_counts"], indent=2))
    print(f"protocol={output_dir / 'protocol.json'}")


if __name__ == "__main__":
    main()
