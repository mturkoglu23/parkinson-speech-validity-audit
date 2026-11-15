"""Recording-chain and signal-level controls requested during manuscript review."""

import csv
import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_matched_representation_ablation import select_threshold

SEEDS = tuple(range(1001, 1021))


def zero_run_features(waveform, rate):
    zero = waveform == 0
    changes = np.diff(np.r_[False, zero, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    lengths = ends - starts
    leading = int(lengths[0]) if len(starts) and starts[0] == 0 else 0
    trailing = int(lengths[-1]) if len(ends) and ends[-1] == len(waveform) else 0
    isolated = int(np.sum(lengths <= 2))
    return {
        "zero_fraction": float(zero.mean()),
        "isolated_zero_runs_per_second": float(isolated / (len(waveform) / rate)),
        "leading_zero_ms": float(1000 * leading / rate),
        "trailing_zero_ms": float(1000 * trailing / rate),
        "has_leading_zero": int(leading > 0),
        "has_trailing_zero": int(trailing > 0),
    }


def recording_chain_features(waveform, rate):
    frame_length = 400
    hop = 160
    if len(waveform) < frame_length:
        waveform = np.pad(waveform, (0, frame_length - len(waveform)))
    count = 1 + (len(waveform) - frame_length) // hop
    frames = np.lib.stride_tricks.as_strided(
        waveform,
        shape=(count, frame_length),
        strides=(waveform.strides[0] * hop, waveform.strides[0]),
        writeable=False,
    )
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-15)
    low_indices = np.flatnonzero(rms <= np.quantile(rms, 0.10))
    if len(low_indices) > 500:
        low_indices = low_indices[np.linspace(0, len(low_indices) - 1, 500).astype(int)]
    low = np.asarray(frames[low_indices], dtype=np.float64)
    window = np.hanning(frame_length)
    spectrum = np.abs(np.fft.rfft(low * window, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(frame_length, 1 / rate)
    high = spectrum[:, (frequencies >= 7000) & (frequencies <= 8000)].sum(axis=1)
    total = spectrum.sum(axis=1) + 1e-15
    zeros = zero_run_features(waveform, rate)
    return {
        "noise_floor_log_rms": float(np.log(np.mean(rms[low_indices]) + 1e-12)),
        "low_energy_dc_offset": float(np.mean(low)),
        "low_energy_7_8khz_ratio": float(np.mean(high / total)),
        "isolated_zero_runs_per_second": zeros["isolated_zero_runs_per_second"],
        "leading_zero_ms": zeros["leading_zero_ms"],
        "trailing_zero_ms": zeros["trailing_zero_ms"],
    }, zeros


def smd(values, labels):
    pd = values[labels == 1]
    hc = values[labels == 0]
    pooled = np.sqrt(((len(pd) - 1) * pd.var(ddof=1) + (len(hc) - 1) * hc.var(ddof=1)) /
                     (len(pd) + len(hc) - 2))
    return float((pd.mean() - hc.mean()) / pooled) if pooled > 0 else None


def metrics(labels, probabilities, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }


def evaluate_nested(matrix, labels):
    rows = []
    for repeat, seed in enumerate(SEEDS, start=1):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        probabilities = np.full(len(labels), np.nan)
        predictions = np.full(len(labels), -1)
        for fold, (fit, test) in enumerate(outer.split(matrix, labels)):
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed * 100 + fold)
            inner_probability = np.full(len(fit), np.nan)
            for train_position, valid_position in inner.split(fit, labels[fit]):
                train = fit[train_position]
                valid = fit[valid_position]
                model = Pipeline([
                    ("scale", StandardScaler()),
                    ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                                probability=True, random_state=seed)),
                ])
                model.fit(matrix[train], labels[train])
                inner_probability[valid_position] = model.predict_proba(matrix[valid])[:, 1]
            selected = select_threshold(labels[fit], inner_probability)
            model = Pipeline([
                ("scale", StandardScaler()),
                ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                            probability=True, random_state=seed)),
            ])
            model.fit(matrix[fit], labels[fit])
            probability = model.predict_proba(matrix[test])[:, 1]
            probabilities[test] = probability
            predictions[test] = probability >= selected["threshold"]
        rows.append({"repeat": repeat, "seed": seed,
                     **metrics(labels, probabilities, predictions)})
    summary = {}
    for key in ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1", "roc_auc"):
        values = np.asarray([row[key] for row in rows])
        summary[key] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
                        "min": float(values.min()), "max": float(values.max())}
    return rows, summary


def save_run(name, participant_rows, feature_names, labels, matrix, extra):
    output = ROOT / "runs" / name
    output.mkdir(parents=True, exist_ok=False)
    seed_rows, summary = evaluate_nested(matrix, labels)
    with (output / "participant_features.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=participant_rows[0].keys())
        writer.writeheader(); writer.writerows(participant_rows)
    with (output / "seed_results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=seed_rows[0].keys())
        writer.writeheader(); writer.writerows(seed_rows)
    result = {"features": feature_names, "repeated_nested_cv": summary, **extra}
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def extract_italian_row(row):
    source = ROOT / row["relative_path"]
    with wave.open(str(source), "rb") as stream:
        rate = stream.getframerate()
        channels = stream.getnchannels()
        width = stream.getsampwidth()
        raw = stream.readframes(stream.getnframes())
    if channels != 1 or width != 2:
        raise RuntimeError(f"Expected mono PCM16 Italian B1 audio: {source}")
    waveform = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    features, zeros = recording_chain_features(waveform, rate)
    return {"speaker_id": row["global_speaker_id"], "label": row["label"],
            **features, **{f"audit_{key}": value for key, value in zeros.items()}}


def italian():
    protocol = json.loads((ROOT / "runs/nested_drift_gtcc_fusion_italian_b1_16k_v1/protocol.json").read_text(encoding="utf-8"))
    feature_names = ["noise_floor_log_rms", "low_energy_dc_offset", "low_energy_7_8khz_ratio",
                     "isolated_zero_runs_per_second", "leading_zero_ms", "trailing_zero_ms"]
    rows = []
    for index in range(len(protocol["rows"])):
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "italian_one", str(index)],
            check=True, capture_output=True, text=True, encoding="utf-8"
        )
        rows.append(json.loads(completed.stdout))
    labels = np.asarray([int(row["label"] == "PD") for row in rows])
    matrix = np.asarray([[row[name] for name in feature_names] for row in rows])
    prevalence = {}
    for label_name, value in (("PD", 1), ("HC", 0)):
        selected = [row for row, target in zip(rows, labels) if target == value]
        prevalence[label_name] = {
            "n": len(selected),
            "leading_zero_n": int(sum(row["audit_has_leading_zero"] for row in selected)),
            "trailing_zero_n": int(sum(row["audit_has_trailing_zero"] for row in selected)),
        }
    distributions = {name: {"PD_mean": float(matrix[labels == 1, index].mean()),
                            "HC_mean": float(matrix[labels == 0, index].mean()),
                            "smd_PD_minus_HC": smd(matrix[:, index], labels)}
                     for index, name in enumerate(feature_names)}
    save_run("italian_b1_recording_chain_control_v1", rows, feature_names, labels, matrix,
             {"leading_trailing_prevalence": prevalence, "distributions": distributions,
              "labels_used_for_feature_extraction": False,
              "noise_region": "lowest-energy 10% of 25-ms frames; maximum 500 frames for FFT"})


def mdvr():
    protocol = json.loads((ROOT / "runs/nested_drift_gtcc_late_fusion_mdvr_reading_v1/protocol.json").read_text(encoding="utf-8"))
    feature_names = ["log_duration", "log_rms", "log_peak", "zero_fraction"]
    rows = []
    for row in protocol["rows"]:
        values = {
            "log_duration": float(np.log(float(row["duration_seconds"]))),
            "log_rms": float(np.log(float(row["rms"]) + 1e-12)),
            "log_peak": float(np.log(float(row["peak_abs"]) + 1e-12)),
            "zero_fraction": float(row["zero_fraction"]),
        }
        rows.append({"speaker_id": row["global_speaker_id"], "label": row["label"], **values})
    labels = np.asarray([int(row["label"] == "PD") for row in rows])
    matrix = np.asarray([[row[name] for name in feature_names] for row in rows])
    distributions = {name: {"PD_mean": float(matrix[labels == 1, index].mean()),
                            "PD_sd": float(matrix[labels == 1, index].std(ddof=1)),
                            "HC_mean": float(matrix[labels == 0, index].mean()),
                            "HC_sd": float(matrix[labels == 0, index].std(ddof=1)),
                            "smd_PD_minus_HC": smd(matrix[:, index], labels)}
                     for index, name in enumerate(feature_names)}
    save_run("mdvr_signal_variable_control_v1", rows, feature_names, labels, matrix,
             {"distributions": distributions, "labels_used_for_feature_extraction": False})


def mdvr_recording_chain():
    """Apply the same six-variable recording-chain fingerprint used for Italian B1 to MDVR."""
    protocol = json.loads((ROOT / "runs/nested_drift_gtcc_late_fusion_mdvr_reading_v1/protocol.json").read_text(encoding="utf-8"))
    feature_names = ["noise_floor_log_rms", "low_energy_dc_offset", "low_energy_7_8khz_ratio",
                     "isolated_zero_runs_per_second", "leading_zero_ms", "trailing_zero_ms"]
    rows = []
    for row in protocol["rows"]:
        waveform, rate = sf.read(ROOT / row["relative_path"], dtype="float32", always_2d=False)
        if waveform.ndim != 1:
            waveform = waveform.mean(axis=1)
        features, zeros = recording_chain_features(waveform, rate)
        rows.append({"speaker_id": row["global_speaker_id"], "label": row["label"],
                     **features, **{f"audit_{key}": value for key, value in zeros.items()}})
    labels = np.asarray([int(row["label"] == "PD") for row in rows])
    matrix = np.asarray([[row[name] for name in feature_names] for row in rows])
    prevalence = {}
    for label_name, value in (("PD", 1), ("HC", 0)):
        selected = [row for row, target in zip(rows, labels) if target == value]
        prevalence[label_name] = {
            "n": len(selected),
            "leading_zero_n": int(sum(row["audit_has_leading_zero"] for row in selected)),
            "trailing_zero_n": int(sum(row["audit_has_trailing_zero"] for row in selected)),
        }
    distributions = {name: {"PD_mean": float(matrix[labels == 1, index].mean()),
                            "PD_sd": float(matrix[labels == 1, index].std(ddof=1)),
                            "HC_mean": float(matrix[labels == 0, index].mean()),
                            "HC_sd": float(matrix[labels == 0, index].std(ddof=1)),
                            "smd_PD_minus_HC": smd(matrix[:, index], labels)}
                     for index, name in enumerate(feature_names)}
    save_run("mdvr_recording_chain_control_v1", rows, feature_names, labels, matrix,
             {"leading_trailing_prevalence": prevalence, "distributions": distributions,
              "labels_used_for_feature_extraction": False,
              "noise_region": "lowest-energy 10% of 25-ms frames; maximum 500 frames for FFT",
              "comparability": "identical six-variable extractor and nested evaluation as Italian B1"})


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "italian_one":
        protocol = json.loads((ROOT / "runs/nested_drift_gtcc_fusion_italian_b1_16k_v1/protocol.json").read_text(encoding="utf-8"))
        print(json.dumps(extract_italian_row(protocol["rows"][int(sys.argv[2])]), ensure_ascii=True))
    elif len(sys.argv) != 2 or sys.argv[1] not in {"italian", "mdvr", "mdvr6"}:
        raise SystemExit("usage: run_recording_chain_controls.py {italian|mdvr|mdvr6}")
    else:
        if sys.argv[1] == "italian":
            italian()
        elif sys.argv[1] == "mdvr6":
            mdvr_recording_chain()
        else:
            mdvr()
