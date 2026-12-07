# Spectrogram-based grid frequency event classification using µPMU measurements

Research code accompanying a manuscript on offline classification of frequency-deviation severity from high-resolution measurements at an operational UK utility-scale solar farm.

**Status:** research release candidate. The scripts are provided for transparency; they have been syntax-checked but have **not** been independently end-to-end tested on the published Figshare resource. Reproducing exact paper results also requires identifying the correct recording days, source file layout, data columns and timestamp conventions.

## Data and citation

The relevant data descriptor is available at https://doi.org/10.1038/s41597-026-07651-z and the Power Grid Frequency Data (PGFD) collection is linked at https://doi.org/10.6084/m9.figshare.c.6809259.v1. **Before asserting exact reproducibility**, verify that the selected days used in the present experiment are included in the public release.

The class labels describe **threshold-defined frequency deviations**, not independently confirmed electrical faults. The code uses nominal 100 Hz sample indices; the source timestamp convention and continuity must be validated before interpreting the results as verified wall-clock durations.

## Repository layout

- `scripts/Class_Labelling_V2.py`: sample-level labels and window-labelling sensitivity (maximum, majority and duration-based).
- `scripts/prepare_leakage_free_dataset.py`: builds NumPy frequency arrays and provisional chronological partition for subsequent re-partitioning.
- `scripts/partition_rare_events_no_leakage.py`: builds the **day-grouped, class-aware** holdout; not chronological forecasting.
- `scripts/build_spectrogram_cache.py`: generates reusable STFT spectrogram PNGs from the manifest, once.
- `scripts/revision_common.py`: shared training and evaluation functions.
- `scripts/train_resnet18.py`, `scripts/train_vgg19.py`, `scripts/train_customcnn.py`: three independent CNN training entrypoints.
- `scripts/recalculate_event_evaluation.py`: grouping-sensitivity and one-to-one retrospective event-alarm matching.
- `results/summary`: aggregated class counts, confusion matrices and model summaries, **not** the original measurements.
- `results/figures`: an example publication figure generated from the summary matrices.

## Environment

Use a Python environment suitable for current PyTorch/torchvision, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

CUDA requires a compatible GPU and PyTorch installation. The VGG19 model is memory-intensive; its feature-extraction layers are frozen in the supplied configuration. Other models and hyperparameters may differ.

## Configuration

The scripts require an external data directory. On Windows PowerShell set, for example:

```powershell
$env:PGFD_DATA_ROOT = "D:\PGFD_data"
```

The directory must contain the study's **selected day folders** (`*_Day_*`) with the expected Parquet columns `Date` and `frequency_l1e_c37`. The default fallback path is `C:\PGFD_data`. The public data release might require formatting to this layout; no automatic public-data importer is included.

## Execution order

Run from the folder containing `scripts`, or launch each script from Spyder:

```bash
python scripts/Class_Labelling_V2.py
python scripts/prepare_leakage_free_dataset.py
python scripts/partition_rare_events_no_leakage.py
python scripts/build_spectrogram_cache.py
python scripts/train_resnet18.py
python scripts/train_customcnn.py
python scripts/train_vgg19.py
python scripts/recalculate_event_evaluation.py
```

The model scripts use cached spectrograms to avoid regenerating them for every run. A complete run requires substantial local storage and computational resources. The main evaluation includes class-weighted training-only sampling and preserves the naturally imbalanced held-out test distribution.

**Do not run** `recalculate_event_evaluation.py` until the three model prediction CSVs and the reference event CSV have been generated in `rare_event_revision/`.

## Evaluation limitations

- Splitting was performed by **whole recording day** to prevent source-sample overlap across partitions.
- Only four Class 2 windows were present in the held-out test partition. Rare-event performance estimates are very uncertain.
- Event-level TP/FP/FN are based on retrospectively grouped threshold excursions and a conservative one-to-one temporal-overlap rule, not verified fault diagnoses.
- Per-window results and source data are deliberately excluded from this repository package to avoid accidental release of potentially restricted/site-specific material.
- Computation time and memory improvements versus direct time-series or deterministic threshold baselines have **not** been benchmarked.

## Sharing and licensing

No open-source licence is included in this preparation package. Add one **only after confirming permission and ownership of the code**, including contributions from any collaborators or institutions. A public GitHub repository does not itself grant unrestricted reuse rights.

Before release: verify raw-data access, inspect scripts for local paths, test a clean run, finalise repository citation metadata and check whether all exact data files are included in the public collection.
