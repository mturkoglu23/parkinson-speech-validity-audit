"""Complementary silence-only controls for MDVR-KCL and NeuroVoz.

Speech-active intervals are detected label-independently with the same energy
VAD parameters used in the manuscript. The complement of the 100-ms-padded
active intervals is concatenated per participant. Participants require at
least 0.5 s of total complementary audio, a rule fixed before evaluation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "data" / "model_cache" / "huggingface")
os.environ["HF_HUB_DISABLE_XET"] = "1"

import librosa
import numpy as np
import opensmile
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from scipy.signal import resample_poly
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model


sys.path.insert(0, str(ROOT / "scripts"))
from run_matched_representation_ablation import run_variant  # noqa: E402
from run_repeated_nested_cv import METRICS  # noqa: E402
from run_neurovoz_critical_controls import evaluate as evaluate_neurovoz  # noqa: E402


MDVR_PROTOCOL = ROOT / "runs" / "nested_drift_gtcc_late_fusion_mdvr_reading_v1" / "protocol.json"
NEURO_PROTOCOL = ROOT / "runs" / "neurovoz_lr_selected_model_v1" / "protocol.json"
FEATURE_ROOT = ROOT / "data" / "features" / "silence_only_controls_v1"
OUTPUT = ROOT / "runs" / "silence_only_controls_v1"
SEEDS = tuple(range(1001, 1021))
MINIMUM_TOTAL_SECONDS = 0.5


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_padded(intervals, length, padding):
    output = []
    for start, end in intervals:
        start, end = max(0, int(start) - padding), min(length, int(end) + padding)
        if output and start <= output[-1][1]:
            output[-1][1] = max(output[-1][1], end)
        else:
            output.append([start, end])
    return output


def complementary_audio(waveform, rate):
    frame = int(round(0.025 * rate))
    hop = int(round(0.010 * rate))
    active = librosa.effects.split(waveform, top_db=35, frame_length=frame, hop_length=hop)
    active = merge_padded(active, len(waveform), int(round(0.1 * rate)))
    complements, cursor = [], 0
    for start, end in active:
        if start > cursor:
            complements.append(waveform[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(waveform):
        complements.append(waveform[cursor:])
    if not complements:
        return np.zeros(0, dtype=np.float32), active
    return np.concatenate(complements).astype(np.float32), active


def model_bundle():
    previous = json.loads((ROOT / "reports" / "wav2vec2_rf_feature_provenance.json").read_text())
    model_path = Path(snapshot_download(
        "facebook/wav2vec2-base", revision=previous["revision"],
        allow_patterns=["config.json", "preprocessor_config.json", previous["weight_file"]],
        local_files_only=True,
    ))
    if sha256(model_path / previous["weight_file"]) != previous["weight_sha256"]:
        raise RuntimeError("Encoder hash mismatch")
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_path, local_files_only=True)
    encoder = Wav2Vec2Model.from_pretrained(model_path, local_files_only=True).eval().to("cuda")
    encoder.requires_grad_(False)
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    return previous, extractor, encoder, smile


def extract_features(native_silence, native_rate, extractor, encoder, smile):
    egemaps = smile.process_signal(native_silence, native_rate).iloc[0].to_numpy(dtype=np.float32)
    divisor = math.gcd(native_rate, 16000)
    waveform = resample_poly(native_silence, 16000 // divisor, native_rate // divisor).astype(np.float32)
    sums = {name: torch.zeros(768, dtype=torch.float64) for name in
            ("mean_l1", "mean_l6", "mean_l11", "mean_abs_l6_minus_l1", "mean_abs_l11_minus_l6")}
    frames = chunks = 0
    for start in range(0, len(waveform), 160000):
        chunk = waveform[start:start + 160000]
        if len(chunk) < 400:
            chunk = np.pad(chunk, (0, 400 - len(chunk)))
        inputs = extractor(chunk, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            states = encoder(inputs.input_values.to("cuda"), output_hidden_states=True).hidden_states
        l1, l6, l11 = states[1][0], states[6][0], states[11][0]
        for name, value in zip(sums, (l1, l6, l11, (l6-l1).abs(), (l11-l6).abs())):
            sums[name] += value.double().sum(0).cpu()
        frames += l1.shape[0]; chunks += 1
    ssl = np.concatenate([(sums[name] / frames).numpy() for name in sums]).astype(np.float32)
    if not np.isfinite(ssl).all() or not np.isfinite(egemaps).all():
        raise RuntimeError("Nonfinite silence-only features")
    return ssl, egemaps, frames, chunks


def prepare_records():
    mdvr = json.loads(MDVR_PROTOCOL.read_text(encoding="utf-8"))
    neuro = json.loads(NEURO_PROTOCOL.read_text(encoding="utf-8"))
    mdvr_records = []
    for row in mdvr["rows"]:
        mdvr_records.append({"speaker_id": row["speaker_id"], "global_speaker_id": row["global_speaker_id"],
                             "label": row["label"], "recordings": [{"relative_path": row["relative_path"],
                                                                       "sha256": row["sha256"]}]})
    neuro_records = [row for row in neuro["participants"] if row["primary_complete_case"]]
    return mdvr, mdvr_records, neuro_records


def extract_dataset(name, records, extractor, encoder, smile):
    destination = FEATURE_ROOT / name
    destination.mkdir(parents=True, exist_ok=False)
    manifest, retained = [], []
    for number, participant in enumerate(records, 1):
        pieces, rates = [], []
        original_seconds = active_counts = 0
        for recording in participant["recordings"]:
            path = ROOT / recording["relative_path"]
            if sha256(path) != recording["sha256"]:
                raise RuntimeError(f"Hash mismatch: {path}")
            waveform, rate = sf.read(path, dtype="float32", always_2d=True)
            waveform = waveform.mean(axis=1)
            silence, active = complementary_audio(waveform, rate)
            pieces.append(silence); rates.append(rate)
            original_seconds += len(waveform) / rate
            active_counts += len(active)
        if len(set(rates)) != 1:
            raise RuntimeError(f"Mixed sample rates within participant: {participant['speaker_id']}")
        rate = rates[0]
        silence = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        seconds = len(silence) / rate
        eligible = seconds >= MINIMUM_TOTAL_SECONDS
        record = {"dataset": name, "speaker_id": participant["speaker_id"],
                  "global_speaker_id": participant["global_speaker_id"], "label": participant["label"],
                  "original_seconds": original_seconds, "silence_seconds": seconds,
                  "silence_fraction": seconds / original_seconds, "active_intervals": active_counts,
                  "minimum_total_seconds": MINIMUM_TOTAL_SECONDS, "eligible": eligible}
        if eligible:
            ssl, egemaps, frames, chunks = extract_features(silence, rate, extractor, encoder, smile)
            path = destination / f"{participant['speaker_id']}.npz"
            np.savez_compressed(path, ssl=ssl, egemaps=egemaps, silence_seconds=seconds,
                                original_seconds=original_seconds)
            record.update({"feature_path": path.relative_to(ROOT).as_posix(),
                           "feature_sha256": sha256(path), "frames": frames, "chunks": chunks})
            retained.append(participant)
        manifest.append(record)
        print(f"{name} {number}/{len(records)} {participant['speaker_id']} silence={seconds:.3f}s eligible={eligible}", flush=True)
    with (destination / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest[0].keys())
        writer.writeheader(); writer.writerows(manifest)
    return retained, manifest


def summarize_rows(rows):
    return {metric: {"mean": float(np.mean([r[metric] for r in rows])),
                     "sd": float(np.std([r[metric] for r in rows], ddof=1)),
                     "min": float(np.min([r[metric] for r in rows])),
                     "max": float(np.max([r[metric] for r in rows]))}
            for metric in METRICS}


def evaluate_mdvr(protocol, records):
    if len(records) != len(protocol["rows"]):
        raise RuntimeError("MDVR silence eligibility changed the locked cohort")
    labels = np.asarray([int(r["label"] == "PD") for r in records])
    features = FEATURE_ROOT / "mdvr"
    matrices = {"ssl": np.asarray([np.load(features / f"{r['speaker_id']}.npz")["ssl"] for r in records]),
                "egemaps": np.asarray([np.load(features / f"{r['speaker_id']}.npz")["egemaps"] for r in records]),
                "conventional": np.zeros((len(records), 101), dtype=np.float32)}
    rows = []
    for repeat, seed in enumerate(SEEDS, 1):
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        outer = [(fold, fit, test) for fold, (fit, test) in enumerate(splitter.split(np.arange(len(labels)), labels))]
        result, _, _ = run_variant("three_layer_means_plus_egemaps", protocol, labels, matrices, outer, seed)
        rows.append({"dataset": "mdvr", "repeat": repeat, "seed": seed,
                     **{metric: result[metric] for metric in METRICS}})
        print(f"mdvr evaluate {repeat}/20 BA={result['balanced_accuracy']:.4f}", flush=True)
    return rows, None


def evaluate_neuro(records):
    labels = np.asarray([int(r["label"] == "PD") for r in records])
    features = FEATURE_ROOT / "neurovoz"
    matrices = {"ssl": np.asarray([np.load(features / f"{r['speaker_id']}.npz")["ssl"] for r in records]),
                "egemaps": np.asarray([np.load(features / f"{r['speaker_id']}.npz")["egemaps"] for r in records]),
                "metadata": np.zeros((len(records), 2)), "technical": np.zeros((len(records), 12))}
    seed_rows, predictions, selections = evaluate_neurovoz(
        "silence_only", records, labels, matrices, variants=("fusion",))
    return seed_rows, predictions


def main():
    if FEATURE_ROOT.exists() or OUTPUT.exists():
        raise RuntimeError("Output already exists")
    FEATURE_ROOT.mkdir(parents=True)
    OUTPUT.mkdir(parents=True)
    previous, extractor, encoder, smile = model_bundle()
    mdvr_protocol, mdvr_records, neuro_records = prepare_records()
    mdvr_retained, mdvr_manifest = extract_dataset("mdvr", mdvr_records, extractor, encoder, smile)
    neuro_retained, neuro_manifest = extract_dataset("neurovoz", neuro_records, extractor, encoder, smile)
    mdvr_rows, _ = evaluate_mdvr(mdvr_protocol, mdvr_retained)
    neuro_rows, neuro_predictions = evaluate_neuro(neuro_retained)
    all_rows = mdvr_rows + neuro_rows
    with (OUTPUT / "seed_results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fieldnames = sorted({key for row in all_rows for key in row})
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(all_rows)
    if neuro_predictions:
        with (OUTPUT / "neurovoz_oof_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=neuro_predictions[0].keys())
            writer.writeheader(); writer.writerows(neuro_predictions)
    result = {
        "method": "complement of label-independent energy-VAD active intervals",
        "top_db": 35, "frame_seconds": 0.025, "hop_seconds": 0.010,
        "active_interval_padding_seconds_each_side": 0.1,
        "minimum_total_complementary_audio_seconds": MINIMUM_TOTAL_SECONDS,
        "encoder_revision": previous["revision"], "encoder_weight_sha256": previous["weight_sha256"],
        "labels_used_for_extraction": False, "test_used_for_selection": False,
        "cohorts": {
            "mdvr": {"input": len(mdvr_records), "eligible": len(mdvr_retained),
                     "hc": sum(r["label"] == "HC" for r in mdvr_retained),
                     "pd": sum(r["label"] == "PD" for r in mdvr_retained)},
            "neurovoz": {"input": len(neuro_records), "eligible": len(neuro_retained),
                         "hc": sum(r["label"] == "HC" for r in neuro_retained),
                         "pd": sum(r["label"] == "PD" for r in neuro_retained)},
        },
        "silence_fraction": {
            "mdvr_mean": float(np.mean([r["silence_fraction"] for r in mdvr_manifest])),
            "neurovoz_mean": float(np.mean([r["silence_fraction"] for r in neuro_manifest])),
        },
        "summary": {"mdvr": summarize_rows(mdvr_rows), "neurovoz": summarize_rows(neuro_rows)},
    }
    (OUTPUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
