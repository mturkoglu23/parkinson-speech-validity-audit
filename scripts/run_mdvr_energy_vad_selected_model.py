"""Label-independent MDVR energy-VAD sensitivity analysis for the selected model."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "data/model_cache/huggingface")
os.environ["HF_HUB_DISABLE_XET"] = "1"

import librosa
import numpy as np
import opensmile
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedKFold
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

sys.path.insert(0, str(ROOT / "scripts"))
from run_matched_representation_ablation import run_variant
from run_repeated_nested_cv import METRICS

PROTOCOL = ROOT / "runs/nested_drift_gtcc_late_fusion_mdvr_reading_v1/protocol.json"
PROCESSED = ROOT / "data/processed/mdvr_reading_energy_vad_v1"
FEATURES = ROOT / "data/features/mdvr_reading_energy_vad_v1"
RUN = ROOT / "runs/repeated_nested_cv_mdvr_vad_selected_v1"
SEEDS = tuple(range(1001, 1021))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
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


def prepare(protocol):
    PROCESSED.mkdir(parents=True, exist_ok=False)
    records = []
    for number, row in enumerate(protocol["rows"], 1):
        source = ROOT / row["relative_path"]
        waveform, rate = sf.read(source, dtype="float32")
        frame = int(round(0.025 * rate))
        hop = int(round(0.010 * rate))
        intervals = librosa.effects.split(waveform, top_db=35, frame_length=frame, hop_length=hop)
        padded = merge_padded(intervals, len(waveform), int(round(0.1 * rate)))
        trimmed = np.concatenate([waveform[start:end] for start, end in padded]).astype(np.float32)
        destination = PROCESSED / f"{row['speaker_id']}.wav"
        sf.write(destination, trimmed, rate, subtype="PCM_24")
        records.append({"speaker_id": row["speaker_id"], "label": row["label"],
                        "intervals": len(padded), "original_seconds": len(waveform) / rate,
                        "retained_seconds": len(trimmed) / rate,
                        "retained_fraction": len(trimmed) / len(waveform),
                        "processed_sha256": sha256(destination)})
        print(f"prepare [{number:02d}/37] {row['speaker_id']} retained={len(trimmed)/len(waveform):.3f}", flush=True)
    manifest = {"method": "librosa.effects.split label-independent energy VAD",
                "top_db": 35, "frame_seconds": 0.025, "hop_seconds": 0.010,
                "padding_seconds_each_side": 0.1, "labels_used_for_vad": False,
                "records": records}
    (PROCESSED / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def extract(protocol):
    FEATURES.mkdir(parents=True, exist_ok=False)
    previous = json.loads((ROOT / "reports/wav2vec2_rf_feature_provenance.json").read_text())
    model_path = Path(snapshot_download(
        "facebook/wav2vec2-base", revision=previous["revision"],
        allow_patterns=["config.json", "preprocessor_config.json", previous["weight_file"]],
        local_files_only=True))
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_path, local_files_only=True)
    encoder = Wav2Vec2Model.from_pretrained(model_path, local_files_only=True).eval().to("cuda")
    encoder.requires_grad_(False)
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    records = []
    for number, row in enumerate(protocol["rows"], 1):
        source = PROCESSED / f"{row['speaker_id']}.wav"
        original, rate = sf.read(source, dtype="float32")
        divisor = math.gcd(rate, 16000)
        waveform = resample_poly(original, 16000 // divisor, rate // divisor).astype(np.float32)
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
            values = (l1, l6, l11, (l6-l1).abs(), (l11-l6).abs())
            for name, value in zip(sums, values):
                sums[name] += value.double().sum(0).cpu()
            frames += l1.shape[0]; chunks += 1
        ssl = np.concatenate([(sums[name] / frames).numpy() for name in sums]).astype(np.float32)
        egemaps = smile.process_signal(original, rate).iloc[0].to_numpy(dtype=np.float32)
        np.save(FEATURES / f"{row['speaker_id']}_ssl.npy", ssl, allow_pickle=False)
        np.save(FEATURES / f"{row['speaker_id']}_egemaps.npy", egemaps, allow_pickle=False)
        records.append({"speaker_id": row["speaker_id"], "chunks": chunks, "frames": frames})
        print(f"extract [{number:02d}/37] {row['speaker_id']} chunks={chunks}", flush=True)
    provenance = {"labels_used_during_extraction": False, "encoder_revision": previous["revision"],
                  "encoder_weight_sha256": previous["weight_sha256"], "records": records}
    (FEATURES / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


def evaluate(protocol):
    RUN.mkdir(parents=True, exist_ok=False)
    labels = np.asarray([int(row["label"] == "PD") for row in protocol["rows"]])
    matrices = {
        "ssl": np.asarray([np.load(FEATURES / f"{row['speaker_id']}_ssl.npy") for row in protocol["rows"]]),
        "egemaps": np.asarray([np.load(FEATURES / f"{row['speaker_id']}_egemaps.npy") for row in protocol["rows"]]),
        "conventional": np.zeros((len(labels), 101), dtype=np.float32),
    }
    rows = []
    for repeat, seed in enumerate(SEEDS, 1):
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        outer = [(fold, fit, test) for fold, (fit, test) in
                 enumerate(splitter.split(np.arange(len(labels)), labels))]
        result, _, _ = run_variant("three_layer_means_plus_egemaps", protocol, labels, matrices, outer, seed)
        rows.append({"repeat": repeat, "seed": seed, **{metric: result[metric] for metric in METRICS}})
        print(f"evaluate {repeat}/20", flush=True)
    summary = {}
    for metric in METRICS:
        values = np.asarray([row[metric] for row in rows])
        summary[metric] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
                           "min": float(values.min()), "max": float(values.max())}
    (RUN / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RUN / "protocol.json").write_text(json.dumps({"seeds": list(SEEDS), "outer_folds": 5,
        "inner_folds": 4, "variant": "three_layer_means_plus_egemaps",
        "labels_used_for_vad": False}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "extract", "evaluate", "all"))
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    phases = ("prepare", "extract", "evaluate") if args.phase == "all" else (args.phase,)
    for phase in phases:
        {"prepare": prepare, "extract": extract, "evaluate": evaluate}[phase](protocol)


if __name__ == "__main__":
    main()
