# Manuscript-aligned aggregate results

This file maps the public aggregate outputs to the principal manuscript claims. It is not a cross-dataset leaderboard because cohorts, languages, tasks, and acquisition protocols differ.

## MDVR-KCL

- Representation-family selection inside the outer procedure: balanced accuracy (BA) `84.08% ± 5.50%`, AUC `0.918 ± 0.031`.
- Retrospectively fixed best candidate: BA `87.86% ± 3.49%`, AUC `0.934 ± 0.023`.
- Silence-only control: BA `42.92% ± 6.06%`, AUC `0.391 ± 0.077`.

The fixed-candidate value is selection-sensitive and must not replace the family-selection estimate when the full selection procedure is the target of inference.

## Italian PVS

- Speech representation: BA `99.88% ± 0.53%`.
- Six-variable recording-chain fingerprint: BA `99.48% ± 1.31%`.

Italian PVS is a shortcut-positive case in this audit. Its ceiling is not interpreted as independent disease-validation evidence.

## NeuroVoz

- Locked primary speech pipeline, N=94: BA `90.19% ± 1.45%`, AUC `0.927 ± 0.009`.
- Technical-residualized speech: BA `67.68% ± 3.25%`.
- Age/sex plus technical residualized speech: BA `67.21% ± 4.45%`.
- Combined nuisance only: BA `70.49% ± 3.22%`.
- Combined nuisance plus speech: BA `87.94% ± 1.37%`.
- Incremental speech contribution over combined nuisance: `+17.45` BA points, participant-clustered 95% CI `+10.78` to `+24.55`.
- Silence-only eligible subset, N=51: BA `52.79% ± 6.44%`, AUC `0.512 ± 0.051`.

The primary estimate contains measurable demographic and technical structure. Incremental speech information remains after the measured nuisance block is included, but the retrospective analyses do not establish a confound-free or causal disease marker.

## Matching and sample-size control

- Same-sex ±5-year matched cohort, N=58: BA `84.74% ± 2.87%`.
- Same-sex ±2-year matched cohort, N=42: BA `79.52% ± 3.03%`.
- Fifty class-balanced random subsets at N=58: mean BA `87.34%`; 2.5–97.5 percentile range across subset means `83.14–93.73%`.
- Fifty class-balanced random subsets at N=42: mean BA `87.44%`; range `77.32–95.51%`.

Both matched estimates lie inside the corresponding random-subset distributions; attenuation cannot be attributed uniquely to demographic matching.

## Released result files

- `runs/neurovoz_selected_primary_v1/results.json`
- `runs/neurovoz_critical_controls_v1/results.json`
- `runs/neurovoz_extended_validity_controls_v1/results.json`
- `runs/neurovoz_extended_validity_controls_v1/cluster_bootstrap.json`
- `runs/neurovoz_extended_validity_controls_v1/incremental_cluster_bootstrap.json`
- `runs/neurovoz_extended_validity_controls_v1/random_size_control_summary.json`
- `runs/silence_only_controls_v1/results.json`

Participant-level predictions and local protocols are intentionally excluded under the NeuroVoz data-use restrictions.
