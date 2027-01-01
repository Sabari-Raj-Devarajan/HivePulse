# HivePulse

HivePulse is a Python starter project for analyzing beehive audio. It provides
recording-level dataset splits, DSP and feature extraction, tabular baselines, a
CNN/MLP hybrid model, per-hive score calibration, Grad-CAM visualization, and
a Streamlit demo.

Scores are experimental audio indicators. In particular, the Colony
Vigor/Biomass value is a spectral proxy, **not a bee count or a direct biomass
measurement**. Queen-presence predictions are not a substitute for inspection
by a beekeeper.

## Setup

Python 3.13 is recommended. Install the pinned dependencies in a virtual
environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place audio recordings under the matching folders in `data/raw/`:

- `queen_present/` and `queen_absent/`: primary queen-presence recordings.
- `gate_bee/` and `gate_nobee/`: optional To-Bee bee/noBee labeled recordings
  or already extracted intervals. These labels describe bee/no-bee audio
  intervals and are not queen-presence labels.
- `noise_eval/`: external noise recordings. These remain noise evaluation data
  and are never treated as queen-absent examples.

The [Kaggle BeeHive Audio Dataset search](https://www.kaggle.com/datasets?search=BeeHive%20Audio%20Dataset)
is a starting point for the primary dataset (download/access may require a
Kaggle account). The To-Bee dataset is available from
[Zenodo record 1321278](https://zenodo.org/records/1321278). Check the source
dataset licenses and terms before redistribution.

## Prepare data

```powershell
python -m src.prepare_data
python -m src.prepare_data --make-noise-stress
```

Preparation splits whole recordings/sources into train/validation/test groups
before creating any 5-second rows in `data/splits/manifest.csv`. Synthetic
white-noise mixtures at 5 dB and 15 dB SNR are written to the ignored
`data/interim/noise_eval/` directory and tagged `noise_eval` in the manifest.
They are evaluation stress tests, not queen-absent labels.

To supply To-Bee time intervals rather than pre-cropped WAVs, create a CSV with
columns `recording,start_seconds,end_seconds,label` where `label` is `bee` or
`nobee`, and run:

```powershell
python -m src.prepare_data --tobee-csv path\to\annotations.csv --tobee-audio-dir path\to\recordings
```

Interval sources are split as complete recordings before their intervals are
chunked. Incomplete trailing windows are discarded.

## Train

```powershell
python -m src.train_baseline
python -m src.train_hybrid
```

The baseline trains standardized SVC and Random Forest classifiers, reports
accuracy, balanced accuracy, macro F1, and confusion matrices, and fits an
Isolation Forest on queen-present training features. Extracted baseline
features are cached under `data/interim/features_baseline/`.

Run a small timed baseline check, then the full baseline:

```powershell
.\.venv\Scripts\python.exe -m src.train_baseline --smoke
.\.venv\Scripts\python.exe -m src.train_baseline
```

The hybrid feature/tensor cache is under `data/interim/features_hybrid/`. For a
short CPU/GPU timing benchmark before the configured 25-epoch run:

```powershell
.\.venv\Scripts\python.exe -m src.train_hybrid --epochs 2 --max-train-samples 256 --max-eval-samples 128
```

The script selects CUDA when available and otherwise explicitly runs on CPU.
The hybrid checkpoint is
`checkpoints/hybrid_best.pt`. Other generated model artifacts and reports are
written under `checkpoints/` and `outputs/`.

## Hive baseline profiles and demo

The app can use an optional 30-second (six-window) baseline recording to create
a per-hive calibration profile. Profiles are stored as
`profiles/<hive_name>.json`; calibration uses bounded z-scores and does not
fine-tune model weights.

```powershell
streamlit run src/app.py
```

Upload a WAV or record from the microphone. The app can show a Grad-CAM overlay
when a trained hybrid checkpoint is available. Drop clearly named WAV demo
clips (for example `healthy.wav`, `queen_absent.wav`, `silent.wav`, or
`noisy.wav`) into `demo_clips/`; the app lists available clips and also
provides generated silence/noise test signals if those examples are absent.
Model-dependent values are explicitly marked unavailable until model artifacts
exist.

## Push this local project to GitHub

The public `Sabari-Raj-Devarajan/HivePulse` repository is created empty so the
local project can be pushed without a README conflict. From this project
directory, with Git installed:

```powershell
git init
git branch -M main
git add .
git commit -m "Initial HivePulse implementation"
git remote add origin https://github.com/Sabari-Raj-Devarajan/HivePulse.git
git push -u origin main
```

## Limitations and viva notes

- Recordings can differ by microphone, hive, placement, weather, and distance;
  recordings from one source must not appear in multiple splits.
- Queen presence, bee/noBee intervals, acoustic noise, and the vigor proxy are
  distinct concepts. Noise evaluation is not a queen-absence class.
- A 100–600 Hz power trend may correlate with acoustic activity in a particular
  setup, but does not measure a colony's bee population.
- The model and calibration outputs need validation on independent hives and
  field conditions. Calibration only adjusts score interpretation; it does not
  improve the classifier.
- Grad-CAM is a visualization of model sensitivity, not causal evidence.
- Real-world decisions should include human review and additional hive
  observations.
