"""Audit the locally supplied NeuroVoz v3 corpus without modifying raw data.

The script treats ``data/audios`` as the canonical audio directory. WAV files
inside ``data/transcriptions`` are checked as possible duplicate copies but are
never added as independent observations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "neurovoz_v3" / "data"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
FILENAME_RE = re.compile(r"^(HC|PD)_(.+)_([0-9]{4})$", re.IGNORECASE)

LR_TASKS = {
    "ABLANDADA",
    "ACAMPADA",
    "BARBAS",
    "BURRO",
    "CALLE",
    "CARMEN",
    "DIABLO",
    "GANGA",
    "MANGA",
    "PAN_VINO",
    "PATATA_BLANDA",
    "PERRO",
    "PETACA_BLANCA",
    "PIDIO",
    "SOMBRA",
    "TOMAS",
}
VOWEL_TASK_RE = re.compile(r"^[AEIOU][123]$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def task_family(task: str) -> str:
    if task in LR_TASKS:
        return "listen_repeat"
    if VOWEL_TASK_RE.fullmatch(task):
        return "sustained_vowel"
    if task == "PATAKA":
        return "ddk"
    if task == "FREE":
        return "spontaneous_monologue"
    return "unknown"


def clean_scalar(value):
    if pd.isna(value):
        return ""
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_metadata(root: Path):
    frames = []
    for group in ("hc", "pd"):
        path = root / "metadata" / f"metadata_{group}.csv"
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frame.columns = [str(column).strip() for column in frame.columns]
        frame["_metadata_file"] = path.name
        frame["_audio_name_raw"] = frame["Audio"].map(lambda value: Path(str(value)).name)
        # The distributed metadata calls the monologue task ESPONTANEA, while
        # the corresponding WAV files use FREE. This is an official naming
        # alias, not a missing recording.
        frame["_audio_name"] = frame["_audio_name_raw"].str.replace(
            "_ESPONTANEA_", "_FREE_", regex=False
        )
        frames.append(frame)
    metadata = pd.concat(frames, ignore_index=True, sort=False)
    by_audio = {}
    duplicate_audio_rows = []
    for _, record in metadata.iterrows():
        name = str(record["_audio_name"])
        if name in by_audio:
            duplicate_audio_rows.append(name)
        by_audio[name] = record
    return metadata, by_audio, sorted(set(duplicate_audio_rows))


def signal_audit(path: Path):
    data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    samples = data.reshape(-1)
    if samples.size == 0:
        return {
            "sample_rate": sample_rate,
            "channels": data.shape[1],
            "frames": 0,
            "duration_seconds": 0.0,
            "peak_abs": 0.0,
            "rms": 0.0,
            "zero_fraction": 0.0,
            "clipping_fraction": 0.0,
            "leading_zero_ms": 0.0,
            "trailing_zero_ms": 0.0,
            "pcm_sha256": "",
        }
    zeros = samples == 0
    nonzero = np.flatnonzero(~zeros)
    if nonzero.size:
        leading = int(nonzero[0])
        trailing = int(samples.size - 1 - nonzero[-1])
    else:
        leading = samples.size
        trailing = samples.size
    return {
        "sample_rate": sample_rate,
        "channels": data.shape[1],
        "frames": data.shape[0],
        "duration_seconds": data.shape[0] / sample_rate,
        "peak_abs": float(np.max(np.abs(samples))),
        "rms": float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))),
        "zero_fraction": float(np.mean(zeros)),
        "clipping_fraction": float(np.mean(np.abs(samples) >= (1.0 - 1.0 / 32768.0))),
        "leading_zero_ms": 1000.0 * leading / sample_rate,
        "trailing_zero_ms": 1000.0 * trailing / sample_rate,
        "pcm_sha256": hashlib.sha256(data.tobytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    arguments = parser.parse_args()

    root = arguments.root.resolve()
    report_dir = arguments.report_dir.resolve()
    audio_dir = root / "audios"
    if not audio_dir.is_dir():
        raise SystemExit(f"Canonical audio directory not found: {audio_dir}")
    report_dir.mkdir(parents=True, exist_ok=True)

    metadata, metadata_by_audio, duplicate_metadata_audio = read_metadata(root)
    rows = []
    decode_errors = []

    for path in sorted(audio_dir.glob("*.wav")):
        match = FILENAME_RE.fullmatch(path.stem)
        if not match:
            decode_errors.append({"path": str(path), "error": "unmapped_filename"})
            continue
        group, task, numeric_id = match.groups()
        group = group.upper()
        task = task.upper()
        speaker_id = f"{group}_{numeric_id}"
        issues = []
        metadata_record = metadata_by_audio.get(path.name)
        if metadata_record is None:
            issues.append("metadata_missing")
        try:
            info = sf.info(path)
            signal = signal_audit(path)
        except Exception as error:  # pragma: no cover - corpus dependent
            decode_errors.append({"path": str(path), "error": repr(error)})
            issues.append("decode_error")
            info = None
            signal = {
                key: ""
                for key in (
                    "sample_rate",
                    "channels",
                    "frames",
                    "duration_seconds",
                    "peak_abs",
                    "rms",
                    "zero_fraction",
                    "clipping_fraction",
                    "leading_zero_ms",
                    "trailing_zero_ms",
                    "pcm_sha256",
                )
            }
        if signal["duration_seconds"] != "" and signal["duration_seconds"] < 0.5:
            issues.append("duration_under_0.5s")
        if signal["rms"] == 0:
            issues.append("all_zero_audio")
        if signal["clipping_fraction"] != "" and signal["clipping_fraction"] > 0.01:
            issues.append("clipping_over_1pct")
        row = {
            "dataset": "neurovoz_v3",
            "relative_path": path.relative_to(PROJECT_ROOT).as_posix(),
            "filename": path.name,
            "speaker_id": speaker_id,
            "global_speaker_id": f"neurovoz_v3:{speaker_id}",
            "label": group,
            "language": "es-ES",
            "task": task,
            "task_family": task_family(task),
            "metadata_match": metadata_record is not None,
            "age": clean_scalar(metadata_record.get("Age", "")) if metadata_record is not None else "",
            "sex": clean_scalar(metadata_record.get("Sex", "")) if metadata_record is not None else "",
            "medication_status": clean_scalar(metadata_record.get("Medication status", "")) if metadata_record is not None else "",
            "updrs_scale": clean_scalar(metadata_record.get("UPDRS scale", "")) if metadata_record is not None else "",
            "hy_stadium": clean_scalar(metadata_record.get("H-Y Stadium", "")) if metadata_record is not None else "",
            "sample_rate": signal["sample_rate"],
            "channels": signal["channels"],
            "subtype": info.subtype if info is not None else "",
            "frames": signal["frames"],
            "duration_seconds": signal["duration_seconds"],
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "pcm_sha256": signal["pcm_sha256"],
            "peak_abs": signal["peak_abs"],
            "rms": signal["rms"],
            "zero_fraction": signal["zero_fraction"],
            "clipping_fraction": signal["clipping_fraction"],
            "leading_zero_ms": signal["leading_zero_ms"],
            "trailing_zero_ms": signal["trailing_zero_ms"],
            "issues": ";".join(issues),
        }
        rows.append(row)

    manifest_path = report_dir / "neurovoz_v3_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    speakers = defaultdict(list)
    for row in rows:
        speakers[row["global_speaker_id"]].append(row)
    participant_path = report_dir / "neurovoz_v3_participants.csv"
    with participant_path.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = [
            "global_speaker_id",
            "speaker_id",
            "label",
            "metadata_match",
            "recordings",
            "listen_repeat_recordings",
            "vowel_recordings",
            "ddk_recordings",
            "monologue_recordings",
            "duration_seconds",
            "age",
            "sex",
            "medication_status",
            "updrs_scale",
            "hy_stadium",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for global_id, records in sorted(speakers.items()):
            metadata_records = [record for record in records if record["metadata_match"]]
            reference = metadata_records[0] if metadata_records else records[0]
            writer.writerow(
                {
                    "global_speaker_id": global_id,
                    "speaker_id": reference["speaker_id"],
                    "label": reference["label"],
                    "metadata_match": bool(metadata_records),
                    "recordings": len(records),
                    "listen_repeat_recordings": sum(r["task_family"] == "listen_repeat" for r in records),
                    "vowel_recordings": sum(r["task_family"] == "sustained_vowel" for r in records),
                    "ddk_recordings": sum(r["task_family"] == "ddk" for r in records),
                    "monologue_recordings": sum(r["task_family"] == "spontaneous_monologue" for r in records),
                    "duration_seconds": sum(float(r["duration_seconds"] or 0) for r in records),
                    "age": reference["age"],
                    "sex": reference["sex"],
                    "medication_status": reference["medication_status"],
                    "updrs_scale": reference["updrs_scale"],
                    "hy_stadium": reference["hy_stadium"],
                }
            )

    audio_names = {row["filename"] for row in rows}
    metadata_names = set(metadata_by_audio)
    file_hash_groups = defaultdict(list)
    pcm_hash_groups = defaultdict(list)
    for row in rows:
        file_hash_groups[row["sha256"]].append(row["filename"])
        if row["pcm_sha256"]:
            pcm_hash_groups[row["pcm_sha256"]].append(row["filename"])

    transcription_wavs = sorted((root / "transcriptions").glob("*.wav"))
    transcription_copy_mismatches = []
    for path in transcription_wavs:
        canonical = audio_dir / path.name
        if not canonical.exists() or sha256_file(path) != sha256_file(canonical):
            transcription_copy_mismatches.append(path.name)

    task_table = {}
    for task in sorted({row["task"] for row in rows}):
        selected = [row for row in rows if row["task"] == task]
        task_table[task] = {
            "family": task_family(task),
            "recordings": len(selected),
            "recording_classes": dict(Counter(row["label"] for row in selected)),
            "speakers": len({row["global_speaker_id"] for row in selected}),
            "speaker_classes": dict(
                Counter({row["global_speaker_id"]: row["label"] for row in selected}.values())
            ),
        }

    metadata_speaker_pairs = {
        f"{str(row.Group).upper()}_{int(row.ID):04d}"
        for row in metadata[["Group", "ID"]].drop_duplicates().itertuples(index=False)
    }
    audio_speaker_ids = {row["speaker_id"] for row in rows}
    durations = [float(row["duration_seconds"]) for row in rows if row["duration_seconds"] != ""]
    metadata_matched_rows = [row for row in rows if row["metadata_match"]]
    metadata_matched_speakers = {
        row["global_speaker_id"] for row in metadata_matched_rows
    }
    analysis_eligible_rows = [
        row
        for row in metadata_matched_rows
        if float(row["duration_seconds"] or 0) >= 0.5
        and "decode_error" not in row["issues"]
        and "all_zero_audio" not in row["issues"]
    ]
    summary = {
        "root": str(root),
        "distributed_audio_directory": str(audio_dir),
        "distributed_audio_files": len(rows),
        "distributed_audio_bytes": sum(int(row["bytes"]) for row in rows),
        "duration_total_seconds": sum(durations),
        "duration_min_seconds": min(durations),
        "duration_max_seconds": max(durations),
        "duration_mean_seconds": float(np.mean(durations)),
        "speakers_from_audio": len(speakers),
        "speaker_classes_from_audio": dict(Counter(records[0]["label"] for records in speakers.values())),
        "metadata_rows": len(metadata),
        "metadata_speakers": len(metadata_speaker_pairs),
        "metadata_speaker_classes": dict(Counter(pair.split("_", 1)[0] for pair in metadata_speaker_pairs)),
        "metadata_matched_audio_files": len(metadata_matched_rows),
        "metadata_matched_speakers": len(metadata_matched_speakers),
        "metadata_matched_speaker_classes": dict(
            Counter(
                {
                    row["global_speaker_id"]: row["label"]
                    for row in metadata_matched_rows
                }.values()
            )
        ),
        "analysis_eligible_audio_files_after_short_file_exclusion": len(analysis_eligible_rows),
        "metadata_monologue_alias": "ESPONTANEA -> FREE",
        "audio_only_speakers": sorted(audio_speaker_ids - metadata_speaker_pairs),
        "metadata_only_speakers": sorted(metadata_speaker_pairs - audio_speaker_ids),
        "metadata_referenced_audio_missing": sorted(metadata_names - audio_names),
        "audio_not_referenced_by_metadata": sorted(audio_names - metadata_names),
        "duplicate_metadata_audio_rows": duplicate_metadata_audio,
        "sample_rates": dict(Counter(str(row["sample_rate"]) for row in rows)),
        "channels": dict(Counter(str(row["channels"]) for row in rows)),
        "subtypes": dict(Counter(row["subtype"] for row in rows)),
        "task_families": dict(Counter(row["task_family"] for row in rows)),
        "tasks": task_table,
        "issue_counts": dict(
            Counter(issue for row in rows for issue in row["issues"].split(";") if issue)
        ),
        "issue_records": [
            {"filename": row["filename"], "issues": row["issues"]}
            for row in rows
            if row["issues"]
        ],
        "decode_errors": decode_errors,
        "duplicate_file_hash_groups": [
            names for names in file_hash_groups.values() if len(names) > 1
        ],
        "duplicate_pcm_hash_groups": [
            names for names in pcm_hash_groups.values() if len(names) > 1
        ],
        "transcription_wav_files": len(transcription_wavs),
        "transcription_wav_copy_mismatches": transcription_copy_mismatches,
        "transcription_text_files": len(list((root / "transcriptions").glob("*.txt"))),
        "audio_feature_rows": len(
            pd.read_csv(root / "audio_features" / "audio_features.csv", encoding="utf-8-sig")
        ),
    }
    summary["integrity_checks"] = {
        "all_distributed_wavs_decoded": not decode_errors,
        "every_metadata_audio_resolved": not summary["metadata_referenced_audio_missing"],
        "metadata_audio_paths_unique": not duplicate_metadata_audio,
        "metadata_rows_equal_matched_audio_files": len(metadata) == len(metadata_matched_rows),
        "no_exact_duplicates_in_distributed_audio": not summary["duplicate_file_hash_groups"],
        "transcription_wavs_are_exact_copies": not transcription_copy_mismatches,
    }
    summary_path = report_dir / "neurovoz_v3_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"manifest={manifest_path}")
    print(f"participants={participant_path}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
