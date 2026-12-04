"""Extract and participant-average frozen wav2vec2/eGeMAPS NeuroVoz features."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "data" / "model_cache" / "huggingface")
os.environ["HF_HUB_DISABLE_XET"] = "1"

import numpy as np
import opensmile
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model


PROTOCOL_PATH = ROOT / "runs" / "neurovoz_lr_selected_model_v1" / "protocol.json"
FEATURE_DIR = ROOT / "data" / "features" / "neurovoz_lr_selected_model_v1"
BLOCKS = (
    "mean_l1", "mean_l6", "mean_l11",
    "mean_abs_l6_minus_l1", "mean_abs_l11_minus_l6",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    config = protocol["config"]
    previous = json.loads(
        (ROOT / "reports" / "wav2vec2_rf_feature_provenance.json").read_text(encoding="utf-8")
    )
    if previous["encoder"] != config["encoder"] or previous["revision"] != config["encoder_revision"]:
        raise RuntimeError("Encoder identity or revision mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the locked extraction run")

    model_path = Path(snapshot_download(
        config["encoder"], revision=config["encoder_revision"],
        allow_patterns=["config.json", "preprocessor_config.json", previous["weight_file"]],
        local_files_only=True,
    ))
    if sha256(model_path / previous["weight_file"]) != previous["weight_sha256"]:
        raise RuntimeError("Cached encoder weight hash mismatch")
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_path, local_files_only=True)
    encoder = Wav2Vec2Model.from_pretrained(model_path, local_files_only=True).eval().to("cuda")
    encoder.requires_grad_(False)
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    if len(smile.feature_names) != config["acoustic_feature_dim"]:
        raise RuntimeError("Unexpected eGeMAPS feature width")

    recording_dir = FEATURE_DIR / "recordings"
    participant_dir = FEATURE_DIR / "participants"
    recording_dir.mkdir(parents=True, exist_ok=True)
    participant_dir.mkdir(parents=True, exist_ok=True)
    chunk_length = config["sample_rate"] * config["chunk_seconds"]
    all_recordings = {
        record["relative_path"]: record
        for participant in protocol["participants"]
        for record in participant["recordings"]
    }

    recording_provenance = []
    for number, (relative_path, record) in enumerate(sorted(all_recordings.items()), start=1):
        source = ROOT / relative_path
        if sha256(source) != record["sha256"]:
            raise RuntimeError(f"Raw audio hash mismatch: {source}")
        destination = recording_dir / f"{source.stem}.npz"
        if destination.exists():
            with np.load(destination, allow_pickle=False) as cached:
                if str(cached["source_sha256"].item()) != record["sha256"]:
                    raise RuntimeError(f"Stale recording cache: {destination}")
                ssl = cached["ssl"]
                egemaps = cached["egemaps"]
                frame_count = int(cached["frames"].item())
                chunk_count = int(cached["chunks"].item())
        else:
            audio, rate = sf.read(source, dtype="float32", always_2d=True)
            if audio.shape[1] != 1:
                raise RuntimeError(f"Audited mono audio expected: {source}")
            divisor = math.gcd(rate, config["sample_rate"])
            waveform = resample_poly(
                audio[:, 0], config["sample_rate"] // divisor, rate // divisor
            ).astype(np.float32)
            sums = {
                name: torch.zeros(encoder.config.hidden_size, dtype=torch.float64)
                for name in BLOCKS
            }
            frame_count = 0
            chunk_count = 0
            for start in range(0, len(waveform), chunk_length):
                chunk = waveform[start:start + chunk_length]
                if len(chunk) < 400:
                    chunk = np.pad(chunk, (0, 400 - len(chunk)))
                inputs = extractor(chunk, sampling_rate=config["sample_rate"], return_tensors="pt")
                with torch.inference_mode():
                    states = encoder(
                        inputs.input_values.to("cuda"), output_hidden_states=True
                    ).hidden_states
                    l1, l6, l11 = (states[index][0] for index in config["transformer_layers"])
                if not (l1.shape == l6.shape == l11.shape):
                    raise RuntimeError(f"Layer alignment failure: {source}")
                sums["mean_l1"] += l1.double().sum(0).cpu()
                sums["mean_l6"] += l6.double().sum(0).cpu()
                sums["mean_l11"] += l11.double().sum(0).cpu()
                sums["mean_abs_l6_minus_l1"] += (l6 - l1).abs().double().sum(0).cpu()
                sums["mean_abs_l11_minus_l6"] += (l11 - l6).abs().double().sum(0).cpu()
                frame_count += l1.shape[0]
                chunk_count += 1
            ssl = np.concatenate([
                (sums[name] / frame_count).numpy() for name in BLOCKS
            ]).astype(np.float32)
            egemaps = smile.process_file(str(source)).iloc[0].to_numpy(dtype=np.float32)
            if ssl.shape != (config["ssl_feature_dim_extracted"],):
                raise RuntimeError(f"Unexpected SSL width: {source} {ssl.shape}")
            if egemaps.shape != (config["acoustic_feature_dim"],):
                raise RuntimeError(f"Unexpected eGeMAPS width: {source} {egemaps.shape}")
            if not np.isfinite(ssl).all() or not np.isfinite(egemaps).all():
                raise RuntimeError(f"Nonfinite feature: {source}")
            np.savez_compressed(
                destination, ssl=ssl, egemaps=egemaps,
                source_sha256=np.asarray(record["sha256"]),
                frames=np.asarray(frame_count), chunks=np.asarray(chunk_count),
            )
        recording_provenance.append({
            "relative_path": relative_path,
            "source_sha256": record["sha256"],
            "feature_path": destination.relative_to(ROOT).as_posix(),
            "feature_sha256": sha256(destination),
            "frames": frame_count,
            "chunks": chunk_count,
        })
        print(f"recording {number}/{len(all_recordings)} {source.name}", flush=True)

    participant_provenance = []
    for number, participant in enumerate(protocol["participants"], start=1):
        ssl_rows, egemaps_rows = [], []
        for record in participant["recordings"]:
            source = ROOT / record["relative_path"]
            with np.load(recording_dir / f"{source.stem}.npz", allow_pickle=False) as item:
                ssl_rows.append(item["ssl"])
                egemaps_rows.append(item["egemaps"])
        ssl = np.mean(np.asarray(ssl_rows, dtype=np.float64), axis=0).astype(np.float32)
        egemaps = np.mean(np.asarray(egemaps_rows, dtype=np.float64), axis=0).astype(np.float32)
        destination = participant_dir / f"{participant['speaker_id']}.npz"
        np.savez_compressed(
            destination, ssl=ssl, egemaps=egemaps,
            recording_count=np.asarray(len(ssl_rows)),
        )
        participant_provenance.append({
            "global_speaker_id": participant["global_speaker_id"],
            "recording_count": len(ssl_rows),
            "feature_path": destination.relative_to(ROOT).as_posix(),
            "feature_sha256": sha256(destination),
        })
        print(f"participant {number}/{len(protocol['participants'])} {participant['speaker_id']}", flush=True)

    provenance = {
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "encoder": config["encoder"],
        "encoder_revision": config["encoder_revision"],
        "encoder_weight_sha256": previous["weight_sha256"],
        "encoder_eval_mode": True,
        "encoder_requires_grad": False,
        "labels_used_during_extraction": False,
        "recording_pooling": "frame-count-weighted mean within each recording",
        "participant_pooling": config["participant_aggregation"],
        "recordings": recording_provenance,
        "participants": participant_provenance,
        "opensmile_version": getattr(opensmile, "__version__", "unknown"),
        "opensmile_feature_names": list(smile.feature_names),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }
    (FEATURE_DIR / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    print(f"features={FEATURE_DIR}")


if __name__ == "__main__":
    main()
