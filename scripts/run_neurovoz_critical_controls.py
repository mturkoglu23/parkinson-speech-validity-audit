"""Critical NeuroVoz robustness controls under repeated nested speaker-level CV.

This script reuses the frozen participant representations. All preprocessing,
feature selection, nuisance residualization, and threshold selection are fitted
inside the corresponding training fold.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "runs/neurovoz_lr_selected_model_v1/protocol.json"
FEATURE_DIR = ROOT / "data/features/neurovoz_lr_selected_model_v1/participants"
OUTPUT_DIR = ROOT / "runs/neurovoz_critical_controls_v1"
SEEDS = tuple(range(1001, 1021))
THRESHOLDS = np.arange(0.35, 0.6501, 0.025)
VARIANTS = (
    "fusion",
    "ssl_only",
    "egemaps_only",
    "metadata_only",
    "technical_only",
    "fusion_age_sex_residualized",
)
METRICS = ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1", "roc_auc")


def select_threshold(labels, probabilities):
    candidates = []
    for threshold in THRESHOLDS:
        predicted = probabilities >= threshold
        candidates.append((
            -balanced_accuracy_score(labels, predicted),
            -f1_score(labels, predicted, average="macro", zero_division=0),
            abs(float(threshold) - 0.5),
            float(threshold),
        ))
    return sorted(candidates)[0][3]


def compute_metrics(labels, probabilities, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def smd(values, labels):
    pd = values[labels == 1]
    hc = values[labels == 0]
    pooled = np.sqrt(((len(pd) - 1) * pd.var(ddof=1) + (len(hc) - 1) * hc.var(ddof=1)) /
                     (len(pd) + len(hc) - 2))
    return float((pd.mean() - hc.mean()) / pooled) if pooled else 0.0


def smd_complete(values, labels):
    keep = np.isfinite(values)
    return smd(values[keep], labels[keep])


def recording_chain_features(waveform, rate):
    """Six low-energy/zero-padding features intended to capture acquisition fingerprints."""
    frame_length, hop = 400, 160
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
    spectrum = np.abs(np.fft.rfft(low * np.hanning(frame_length), axis=1)) ** 2
    frequencies = np.fft.rfftfreq(frame_length, 1 / rate)
    high = spectrum[:, (frequencies >= 7000) & (frequencies <= 8000)].sum(axis=1)
    total = spectrum.sum(axis=1) + 1e-15
    zero = waveform == 0
    changes = np.diff(np.r_[False, zero, False].astype(np.int8))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    lengths = ends - starts
    leading = int(lengths[0]) if len(starts) and starts[0] == 0 else 0
    trailing = int(lengths[-1]) if len(ends) and ends[-1] == len(waveform) else 0
    isolated = int(np.sum(lengths <= 2))
    return np.asarray([
        np.log(np.mean(rms[low_indices]) + 1e-12),
        np.mean(low),
        np.mean(high / total),
        isolated / (len(waveform) / rate),
        1000 * leading / rate,
        1000 * trailing / rate,
    ], dtype=np.float64)


def load_data():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    participants = [row for row in protocol["participants"] if row["primary_complete_case"]]
    labels = np.asarray([int(row["label"] == "PD") for row in participants], dtype=int)
    ssl, egemaps = [], []
    for row in participants:
        with np.load(FEATURE_DIR / f"{row['speaker_id']}.npz", allow_pickle=False) as item:
            ssl.append(item["ssl"][:2304])
            egemaps.append(item["egemaps"])
    def numeric(value):
        return float(value) if str(value).strip() else np.nan
    metadata = np.asarray([[numeric(row["age"]), numeric(row["sex"])] for row in participants])
    technical = []
    for position, row in enumerate(participants, start=1):
        recording_features = []
        for recording in row["recordings"]:
            waveform, rate = sf.read(ROOT / recording["relative_path"], dtype="float32", always_2d=False)
            if waveform.ndim != 1:
                waveform = waveform.mean(axis=1)
            recording_features.append(recording_chain_features(waveform, rate))
        values = np.asarray(recording_features)
        technical.append(np.concatenate([values.mean(axis=0), values.std(axis=0, ddof=1)]))
        if position % 10 == 0 or position == len(participants):
            print(f"technical features: {position}/{len(participants)}", flush=True)
    return protocol, participants, labels, {
        "ssl": np.asarray(ssl, dtype=np.float32),
        "egemaps": np.asarray(egemaps, dtype=np.float32),
        "metadata": metadata,
        "technical": np.asarray(technical, dtype=np.float64),
    }


def base_classifier(seed):
    return Pipeline([
        ("scale", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                    probability=True, random_state=seed)),
    ])


def fit_bundle(variant, matrices, labels, indices, seed):
    if variant == "metadata_only":
        model = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000,
                                             random_state=seed)),
        ])
        model.fit(matrices["metadata"][indices], labels[indices])
        return {"model": model}
    if variant == "technical_only":
        model = base_classifier(seed)
        model.fit(matrices["technical"][indices], labels[indices])
        return {"model": model}

    ssl = matrices["ssl"]
    egemaps = matrices["egemaps"]
    residualizers = None
    if variant == "fusion_age_sex_residualized":
        nuisance = matrices["metadata"]
        imputer = SimpleImputer(strategy="median", add_indicator=True).fit(nuisance[indices])
        nuisance_complete = imputer.transform(nuisance)
        ssl_reg = LinearRegression().fit(nuisance_complete[indices], ssl[indices])
        eg_reg = LinearRegression().fit(nuisance_complete[indices], egemaps[indices])
        ssl = ssl - ssl_reg.predict(nuisance_complete)
        egemaps = egemaps - eg_reg.predict(nuisance_complete)
        residualizers = (imputer, ssl_reg, eg_reg)

    if variant == "ssl_only":
        ssl_selector = SelectKBest(f_classif, k=12).fit(ssl[indices], labels[indices])
        matrix = ssl_selector.transform(ssl[indices])
        eg_selector = None
    elif variant == "egemaps_only":
        eg_selector = SelectKBest(f_classif, k=8).fit(egemaps[indices], labels[indices])
        matrix = eg_selector.transform(egemaps[indices])
        ssl_selector = None
    else:
        ssl_selector = SelectKBest(f_classif, k=12).fit(ssl[indices], labels[indices])
        eg_selector = SelectKBest(f_classif, k=8).fit(egemaps[indices], labels[indices])
        matrix = np.concatenate([
            ssl_selector.transform(ssl[indices]), eg_selector.transform(egemaps[indices])
        ], axis=1)
    model = base_classifier(seed)
    model.fit(matrix, labels[indices])
    return {"model": model, "ssl_selector": ssl_selector, "eg_selector": eg_selector,
            "residualizers": residualizers}


def predict_bundle(variant, bundle, matrices, indices):
    if variant == "metadata_only":
        return bundle["model"].predict_proba(matrices["metadata"][indices])[:, 1]
    if variant == "technical_only":
        return bundle["model"].predict_proba(matrices["technical"][indices])[:, 1]
    ssl, egemaps = matrices["ssl"], matrices["egemaps"]
    if bundle["residualizers"] is not None:
        imputer, ssl_reg, eg_reg = bundle["residualizers"]
        nuisance = matrices["metadata"]
        nuisance_complete = imputer.transform(nuisance)
        ssl = ssl - ssl_reg.predict(nuisance_complete)
        egemaps = egemaps - eg_reg.predict(nuisance_complete)
    if variant == "ssl_only":
        matrix = bundle["ssl_selector"].transform(ssl[indices])
    elif variant == "egemaps_only":
        matrix = bundle["eg_selector"].transform(egemaps[indices])
    else:
        matrix = np.concatenate([
            bundle["ssl_selector"].transform(ssl[indices]),
            bundle["eg_selector"].transform(egemaps[indices]),
        ], axis=1)
    return bundle["model"].predict_proba(matrix)[:, 1]


def evaluate(name, participants, labels, matrices, variants=VARIANTS):
    seed_results, predictions, selections = [], [], []
    indices = np.arange(len(labels))
    for variant in variants:
        for repeat, seed in enumerate(SEEDS, start=1):
            outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            repeat_rows = []
            for fold, (fit, test) in enumerate(outer.split(indices, labels)):
                inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed * 100 + fold)
                inner_prob = np.full(len(fit), np.nan)
                for train_pos, valid_pos in inner.split(fit, labels[fit]):
                    train, valid = fit[train_pos], fit[valid_pos]
                    bundle = fit_bundle(variant, matrices, labels, train, seed)
                    inner_prob[valid_pos] = predict_bundle(variant, bundle, matrices, valid)
                threshold = select_threshold(labels[fit], inner_prob)
                bundle = fit_bundle(variant, matrices, labels, fit, seed)
                probability = predict_bundle(variant, bundle, matrices, test)
                predicted = (probability >= threshold).astype(int)
                selections.append({"analysis": name, "variant": variant, "repeat": repeat,
                                   "seed": seed, "fold": fold, "threshold": threshold})
                for index, prob, pred in zip(test, probability, predicted):
                    row = {"analysis": name, "variant": variant, "repeat": repeat, "seed": seed,
                           "fold": fold, "speaker_id": participants[int(index)]["speaker_id"],
                           "label": int(labels[index]), "probability_pd": float(prob),
                           "predicted_label": int(pred)}
                    repeat_rows.append(row); predictions.append(row)
            y = np.asarray([row["label"] for row in repeat_rows])
            prob = np.asarray([row["probability_pd"] for row in repeat_rows])
            pred = np.asarray([row["predicted_label"] for row in repeat_rows])
            result = compute_metrics(y, prob, pred)
            seed_results.append({"analysis": name, "variant": variant, "repeat": repeat,
                                 "seed": seed, **result})
            print(f"{name} {variant} {repeat}/20 BA={result['balanced_accuracy']:.4f} "
                  f"AUC={result['roc_auc']:.4f}", flush=True)
    return seed_results, predictions, selections


def matched_indices(participants, labels, caliper=5.0):
    chosen = []
    for sex in (0.0, 1.0):
        pd = np.asarray([i for i, row in enumerate(participants)
                         if labels[i] == 1 and str(row["age"]).strip() and
                         str(row["sex"]).strip() and float(row["sex"]) == sex])
        hc = np.asarray([i for i, row in enumerate(participants)
                         if labels[i] == 0 and str(row["age"]).strip() and
                         str(row["sex"]).strip() and float(row["sex"]) == sex])
        costs = np.abs(np.asarray([float(participants[i]["age"]) for i in pd])[:, None] -
                       np.asarray([float(participants[i]["age"]) for i in hc])[None, :])
        pd_pos, hc_pos = linear_sum_assignment(costs)
        chosen.extend([int(pd[p]) for p, h in zip(pd_pos, hc_pos) if costs[p, h] <= caliper])
        chosen.extend([int(hc[h]) for p, h in zip(pd_pos, hc_pos) if costs[p, h] <= caliper])
    return np.asarray(sorted(chosen), dtype=int)


def summarize(seed_rows):
    summary = {}
    groups = sorted({(row["analysis"], row["variant"]) for row in seed_rows})
    for analysis, variant in groups:
        selected = [row for row in seed_rows if row["analysis"] == analysis and row["variant"] == variant]
        summary[f"{analysis}:{variant}"] = {
            metric: {"mean": float(np.mean([row[metric] for row in selected])),
                     "sd": float(np.std([row[metric] for row in selected], ddof=1)),
                     "min": float(np.min([row[metric] for row in selected])),
                     "max": float(np.max([row[metric] for row in selected]))}
            for metric in METRICS
        }
    primary = {row["seed"]: row for row in seed_rows
               if row["analysis"] == "primary" and row["variant"] == "fusion"}
    deltas = {}
    if primary:
        for variant in VARIANTS[1:]:
            comparison = {row["seed"]: row for row in seed_rows
                          if row["analysis"] == "primary" and row["variant"] == variant}
            if set(comparison) != set(primary):
                continue
            deltas[variant] = {
                metric: float(np.mean([comparison[seed][metric] - primary[seed][metric]
                                       for seed in sorted(primary)]))
                for metric in METRICS
            }
    return summary, deltas


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def main():
    if OUTPUT_DIR.exists():
        raise RuntimeError(f"Output already exists: {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True)
    protocol, participants, labels, matrices = load_data()
    seed_rows, predictions, selections = evaluate("primary", participants, labels, matrices)

    off_keep = np.asarray([i for i, row in enumerate(participants)
                           if row["medication_status"].upper() != "OFF"], dtype=int)
    rows, preds, sels = evaluate(
        "off_excluded", [participants[i] for i in off_keep], labels[off_keep],
        {key: value[off_keep] for key, value in matrices.items()}, variants=("fusion",),
    )
    seed_rows.extend(rows); predictions.extend(preds); selections.extend(sels)

    matched = matched_indices(participants, labels)
    rows, preds, sels = evaluate(
        "age_sex_matched", [participants[i] for i in matched], labels[matched],
        {key: value[matched] for key, value in matrices.items()}, variants=("fusion",),
    )
    seed_rows.extend(rows); predictions.extend(preds); selections.extend(sels)

    summary, deltas = summarize(seed_rows)
    demographics = {
        "primary": {
            "n": len(labels), "hc": int((labels == 0).sum()), "pd": int((labels == 1).sum()),
            "age_hc_mean": float(np.nanmean(matrices["metadata"][labels == 0, 0])),
            "age_pd_mean": float(np.nanmean(matrices["metadata"][labels == 1, 0])),
            "age_smd_pd_minus_hc": smd_complete(matrices["metadata"][:, 0], labels),
            "sex1_hc_fraction": float(np.nanmean(matrices["metadata"][labels == 0, 1])),
            "sex1_pd_fraction": float(np.nanmean(matrices["metadata"][labels == 1, 1])),
            "missing_age": int(np.isnan(matrices["metadata"][:, 0]).sum()),
            "missing_sex": int(np.isnan(matrices["metadata"][:, 1]).sum()),
        },
        "matched": {
            "n": len(matched), "hc": int((labels[matched] == 0).sum()),
            "pd": int((labels[matched] == 1).sum()), "caliper_years": 5.0,
            "age_hc_mean": float(matrices["metadata"][matched][labels[matched] == 0, 0].mean()),
            "age_pd_mean": float(matrices["metadata"][matched][labels[matched] == 1, 0].mean()),
            "age_smd_pd_minus_hc": smd(matrices["metadata"][matched, 0], labels[matched]),
            "sex1_hc_fraction": float(matrices["metadata"][matched][labels[matched] == 0, 1].mean()),
            "sex1_pd_fraction": float(matrices["metadata"][matched][labels[matched] == 1, 1].mean()),
        },
        "off_excluded_n": int(len(off_keep)),
        "off_excluded_count": int(len(labels) - len(off_keep)),
    }
    result = {
        "dataset": "NeuroVoz v1.0.0", "task": "16 listen-and-repeat sentences",
        "evaluation": "20x repeated 5-fold outer / 4-fold inner speaker-level nested CV",
        "test_used_for_selection": False,
        "technical_features": [
            "noise_floor_log_rms", "low_energy_dc_offset", "low_energy_7_8khz_ratio",
            "isolated_zero_runs_per_second", "leading_zero_ms", "trailing_zero_ms",
            "plus participant-level SD for each feature",
        ],
        "demographics": demographics, "summary": summary,
        "paired_mean_delta_vs_fusion": deltas,
    }
    write_csv(OUTPUT_DIR / "seed_results.csv", seed_rows)
    write_csv(OUTPUT_DIR / "oof_predictions.csv", predictions)
    write_csv(OUTPUT_DIR / "fold_selections.csv", selections)
    (OUTPUT_DIR / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
