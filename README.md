# Parkinson Speech Dataset Validity Audit

This repository contains the reproducibility materials for the study **Dataset Validity and Model-Selection Fragility in Speaker-Independent Speech-Based Parkinson's Disease Detection**.

The study evaluates speaker-independent Parkinson's disease classification in MDVR-KCL, Italian Parkinson's Voice and Speech (Italian PVS), and controlled-access NeuroVoz. Its primary contribution is a validity audit of representation selection, split sensitivity, acquisition shortcuts, demographic and technical nuisance structure, and silence-only controls. It does not claim that the internally best-performing representation is clinically deployable, externally validated, or universally superior.

## Repository contents

- `scripts/`: analysis, repeated nested cross-validation, conditional permutation, bootstrap, residualization, recording-chain, and energy-VAD code.
- `configs/`: non-sensitive model and evaluation configuration.
- `runs/`: protocol files and aggregate or pseudonymized outputs for the principal analyses.
- `nested_family_selection_mdvr_v1/`: selection-adjusted MDVR-KCL results.
- `selected_participant_bootstrap_mdvr_v1/` and `selected_participant_bootstrap_italian_v1/`: participant-cluster bootstrap outputs.
- `mdvr_recording_chain_control_v1/`: symmetric six-variable recording-chain control on MDVR-KCL.
- `runs/neurovoz_selected_primary_v1/`: aggregate locked-model NeuroVoz result.
- `runs/neurovoz_critical_controls_v1/`: aggregate demographic, technical, residualization, matching, and sensitivity results.
- `runs/neurovoz_extended_validity_controls_v1/`: technical/combined residualization, combined-nuisance, incremental-speech, and random-size controls.
- `runs/silence_only_controls_v1/`: aggregate MDVR-KCL and NeuroVoz silence-only results.
- `runs/neurovoz_nested_hyperparameter_selection_v1/`, `runs/neurovoz_task_aware_fusion_v1/`, and `runs/neurovoz_consistency_guarded_fusion_full_v1/`: reported negative development experiments.
- `docs/RESULTS_SUMMARY.md`: manuscript-aligned result map and interpretation limits.

Raw audio, original file paths, personal names, pretrained model weights, access-controlled metadata, participant-level NeuroVoz predictions, generated participant protocols, and NeuroVoz study identifiers are not included. Only code, non-sensitive configurations, seed-level aggregate metrics, and class-level summaries permitted by the data-use agreement are released for NeuroVoz.

## Data access

Obtain the source datasets from their official records and comply with their respective terms:

- MDVR-KCL: <https://doi.org/10.5281/zenodo.2867216>
- Italian Parkinson's Voice and Speech: <https://doi.org/10.21227/aw6b-tg17>
- NeuroVoz descriptor: <https://doi.org/10.1038/s41597-024-04186-z>
- NeuroVoz distribution: Zenodo record `13647600`, available through controlled research access and a data-use agreement.

NeuroVoz was used in the reported experiments. The repository cannot redistribute its audio or restricted metadata. Authorized users must place their local copy under `data/neurovoz_v3/data/` or pass the corresponding local root to the audit script. Running `scripts/audit_neurovoz.py` generates the local manifest required by `configs/neurovoz_lr_selected_model.json`; that manifest and the participant protocol remain ignored by Git.

## Environment

Python 3.10 was used for the reported analyses. Create an isolated environment and install the pinned dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For Linux or macOS, activate the environment with `source .venv/bin/activate`.

## Principal analysis entry points

The principal scripts expose their arguments through `--help`:

```bash
python scripts/run_matched_representation_ablation.py --help
python scripts/run_repeated_nested_cv.py --help
python scripts/run_nested_permutation_test.py --help
python scripts/run_selected_bootstrap_ci.py --help
python scripts/run_mdvr_energy_vad_selected_model.py --help
python scripts/audit_neurovoz.py --help
```

Examples of the principal repeated analyses are:

```bash
python scripts/run_repeated_nested_cv.py --dataset mdvr --version v2
python scripts/run_repeated_nested_cv.py --dataset italian --version v2
python scripts/run_nested_permutation_test.py --dataset mdvr --version v2
python scripts/run_nested_permutation_test.py --dataset italian --version v2
```

The principal NeuroVoz sequence is:

```bash
python scripts/audit_neurovoz.py --root data/neurovoz_v3/data
python scripts/prepare_neurovoz_lr_selected_model.py
python scripts/extract_neurovoz_lr_selected_features.py
python scripts/run_neurovoz_selected_model.py --cohort primary --version v1
python scripts/run_neurovoz_critical_controls.py
python scripts/run_neurovoz_strict_matching.py
python scripts/run_neurovoz_extended_validity_controls.py
python scripts/analyze_neurovoz_incremental_controls.py
python scripts/run_silence_only_controls.py
```

The extraction scripts verify the frozen wav2vec 2.0 revision and weight hash recorded in the local feature-provenance file. Commands that create an existing run directory stop rather than overwrite earlier results.

These scripts expect the locally prepared feature caches and protocol-compatible source data described by the corresponding JSON files. They do not download or redistribute either speech corpus. Completed run directories are retained in the repository for transparent inspection of the reported results.

## Interpretation notes

- All evaluation partitions are speaker-independent.
- Feature selection, scaling, model fitting, probability estimation, and threshold selection are performed inside the appropriate development folds.
- The conditional permutation analysis is conditional on the already selected representation; it does not repeat the earlier comparison among all ten representations.
- The Italian recording-chain fingerprint is a post-hoc exploratory audit, not a prespecified external validation model.
- Near-perfect Italian B1 performance must not be interpreted as disease-specific evidence because acquisition-related variables reproduce the performance ceiling.
- MDVR-KCL representation-family selection inside the outer loop produced a lower, less optimistic estimate than the retrospectively fixed best candidate.
- The NeuroVoz classifier was refitted within NeuroVoz; this is a locked-method internal evaluation, not zero-shot transfer or prospective external validation.
- NeuroVoz technical and combined residualization showed substantial attenuation, while speech added information beyond the measured combined nuisance block. Neither result proves causal disease specificity.
- The NeuroVoz silence-only result applies only to participants with at least 0.5 s of complementary audio.
- Matched-cohort attenuation cannot be attributed uniquely to demographic balance because the matched estimates remained inside size-matched random-subset distributions.

## Citation

Please cite the associated article when bibliographic information becomes available. A DOI and final citation will be added after publication.

