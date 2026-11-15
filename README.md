# Parkinson Speech Dataset Validity Audit

This repository contains the reproducibility materials for the study **Dataset Validity and Model-Selection Fragility in Speaker-Independent Speech-Based Parkinson's Disease Detection**.

The study evaluates speaker-independent Parkinson's disease classification on MDVR-KCL and the Italian Parkinson's Voice and Speech corpus. Its primary contribution is a validity audit of representation selection, split sensitivity, and acquisition-related shortcuts. It does not claim that the internally best-performing representation is clinically deployable or universally superior.

## Repository contents

- `scripts/`: analysis, repeated nested cross-validation, conditional permutation, bootstrap, residualization, recording-chain, and energy-VAD code.
- `runs/`: protocol files and aggregate or pseudonymized outputs for the principal analyses.
- `nested_family_selection_mdvr_v1/`: selection-adjusted MDVR-KCL results.
- `selected_participant_bootstrap_mdvr_v1/` and `selected_participant_bootstrap_italian_v1/`: participant-cluster bootstrap outputs.
- `mdvr_recording_chain_control_v1/`: symmetric six-variable recording-chain control on MDVR-KCL.

Raw audio, original file paths, personal names, pretrained model weights, and access-controlled data are not included. Participant identifiers in the distributed CSV files are pseudonymous study identifiers.

## Data access

Obtain the source datasets from their official records and comply with their respective terms:

- MDVR-KCL: <https://doi.org/10.5281/zenodo.2867216>
- Italian Parkinson's Voice and Speech: <https://doi.org/10.21227/aw6b-tg17>

NeuroVoz was not used in the reported experiments and is not required to reproduce the internal validity audit.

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
```

Examples of the principal repeated analyses are:

```bash
python scripts/run_repeated_nested_cv.py --dataset mdvr --version v2
python scripts/run_repeated_nested_cv.py --dataset italian --version v2
python scripts/run_nested_permutation_test.py --dataset mdvr --version v2
python scripts/run_nested_permutation_test.py --dataset italian --version v2
```

These scripts expect the locally prepared feature caches and protocol-compatible source data described by the corresponding JSON files. They do not download or redistribute either speech corpus. Completed run directories are retained in the repository for transparent inspection of the reported results.

## Interpretation notes

- All evaluation partitions are speaker-independent.
- Feature selection, scaling, model fitting, probability estimation, and threshold selection are performed inside the appropriate development folds.
- The conditional permutation analysis is conditional on the already selected representation; it does not repeat the earlier comparison among all ten representations.
- The Italian recording-chain fingerprint is a post-hoc exploratory audit, not a prespecified external validation model.
- Near-perfect Italian B1 performance must not be interpreted as disease-specific evidence because acquisition-related variables reproduce the performance ceiling.

## Citation

Please cite the associated article when bibliographic information becomes available. A DOI and final citation will be added after publication.

