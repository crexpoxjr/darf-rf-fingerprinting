# DARF RF Fingerprinting

**Robust device analog/RF fingerprint (DARF) classification.** This is a reproducible PyTorch pipeline that identifies
individual radio transmitters from the small analog imperfections in the signals they emit. It compares compact CNN
baselines with a small HyperNEAT-inspired neuroevolution prototype under clean, impaired, shifted, and adversarial
conditions, using the public **ORACLE** and **WiSig** datasets. It is designed so that in-house DARF recordings can be
plugged in later.

> **New to the code?** Read [`docs/DARF_Codebase_Guide.pdf`](docs/DARF_Codebase_Guide.pdf). It explains every Python
> file, what it does and how it does it, with background on the RF and machine-learning concepts involved.

---

## Contents

1. [What the pipeline does](#1-what-the-pipeline-does)
2. [Repository layout](#2-repository-layout)
3. [Requirements](#3-requirements)
4. [Installation](#4-installation)
5. [Getting the datasets](#5-getting-the-datasets)
6. [Reproducing the experiments (local machine)](#6-reproducing-the-experiments-local-machine)
7. [Training on a remote GPU with the notebooks](#7-training-on-a-remote-gpu-with-the-notebooks)
8. [Configuration reference](#8-configuration-reference)
9. [What every run saves](#9-what-every-run-saves)
10. [The robustness suite](#10-the-robustness-suite)
11. [Reproducibility checklist](#11-reproducibility-checklist)
12. [Known limitations and open items](#12-known-limitations-and-open-items)
13. [Troubleshooting](#13-troubleshooting)
14. [References](#14-references)

---

## 1. What the pipeline does

```
raw RF recordings ──► convert to I/Q windows ──► grouped train/val/test split ──► train model ──► evaluate
 (SigMF / pickle)      X.npy, y.npy, manifest      (no recording in two splits)    (CNN or        metrics, confusion
                                                                                    neuroevolution) matrix, curves
                                                                                         │
                                                                                         ▼
                                                              robustness suite: SNR, CFO, phase, timing, fading,
                                                              cross-receiver, cross-day, FGSM/PGD
```

| Component | Implemented |
|---|---|
| Datasets | ORACLE dataset1 (16 USRP X310 transmitters, 6 distances), WiSig ManySig / SingleDay (WiFi, many receivers and days), toy synthetic generator |
| Input representations | Raw I/Q `[2, T]`; I/Q + magnitude + phase `[4, T]` |
| Models | Small 1D CNN (`cnn1d`), multi-channel 1D CNN (`cnn1d_multi`), HyperNEAT-inspired indirect-encoding prototype (`hypernea_proto`), its gradient-trained twin (`hypernea_hybrid`), and a CNN whose convolution kernels a CPPN generates (`hypernea_conv`) |
| Training | Adam + cross-entropy for CNNs and the hybrid; elitist evolutionary search for the prototype, with per-generation seed rotation and an overfitting penalty |
| Metrics | Accuracy, macro-F1, per-class precision/recall, confusion matrix; parameter count and latency (notebooks) |
| Robustness | AWGN SNR sweep, carrier-frequency offset, phase rotation, timing offset, Rayleigh/Rician/multipath fading, cross-receiver and cross-day retraining, FGSM and PGD |
| Remote GPUs | Three Jupyter notebooks for Google Colab, Kaggle, or any JupyterLab server |

## 2. Repository layout

```
darf-rf-fingerprinting/
├── README.md                     ← this file
├── requirements.txt              ← Python dependencies
├── configs/                      ← one YAML file per experiment (the single source of truth for a run)
│   ├── 1dcnn.yaml                    ORACLE, small 1D CNN, raw I/Q
│   ├── multi_1dcnn.yaml              ORACLE, multi-channel CNN, I/Q + magnitude + phase, [4, 512]
│   ├── oracle_hypernea_proto.yaml    ORACLE, HyperNEAT-inspired prototype (evolved)
│   ├── oracle_hypernea_hybrid.yaml   ORACLE, same CPPN + substrate trained by gradient descent
│   ├── wisig_1dcnn.yaml              WiSig ManySig, small 1D CNN
│   ├── wisig_multi_1dcnn.yaml        WiSig ManySig, multi-channel CNN
│   ├── wisig_hypernea_proto.yaml     WiSig ManySig, HyperNEAT-inspired prototype (evolved)
│   ├── wisig_hypernea_hybrid.yaml    WiSig ManySig, same CPPN + substrate trained by gradient descent
│   ├── oracle_hypernea_conv.yaml     ORACLE, CPPN-generated conv kernels + trained head
│   └── wisig_hypernea_conv.yaml      WiSig ManySig, CPPN-generated conv kernels + trained head
├── docs/
│   └── DARF_Codebase_Guide.pdf   ← learning guide: every Python file explained
├── notebooks/                    ← remote-GPU notebooks (Colab / Kaggle / JupyterLab)
│   ├── 01_gpu_setup_and_dataset_sanity.ipynb
│   ├── 02_gpu_training_and_baselines.ipynb
│   └── 03_gpu_robustness_and_plots.ipynb
├── src/
│   ├── datasets/                 ← converters (raw → X.npy/y.npy/manifest) and PyTorch loaders
│   │   ├── oracle_converter.py
│   │   ├── wisig_converter.py
│   │   ├── oracle_loader.py          (generic loader for any converted dataset)
│   │   ├── synthetic_dataset.py
│   │   └── ORACLE_DATASET_README.md  (ORACLE dataset notes)
│   ├── models/                   ← cnn1d.py, cnn1d_multi.py, hypernea_proto.py, hypernea_hybrid.py, hypernea_conv.py
│   ├── training/                 ← train.py (entry point), neuroevolution.py
│   ├── evaluation/               ← metrics.py, robustness_suite.py
│   ├── utils/                    ← notebook_utils.py (helpers used by the notebooks)
│   └── toy_generator.py          ← synthetic I/Q devices for debugging
├── oracle_dataset_runner.py      ← convert ORACLE without training
├── validate_oracle_dataset.py    ← integrity checks + statistics for a converted dataset
├── train_oracle_cnn.py           ← shortcut: train with configs/1dcnn.yaml
├── test_dataset.py               ← install smoke test using the toy generator
└── tests/                        ← (empty, unit tests planned)

Created at run time (git-ignored):
├── src/datasets/ORACLE/, src/datasets/WiSig/   raw datasets you download
├── datasets/<name>/                            converted datasets
├── results/<run>/                              one folder per training run
└── configs/generated/, exports/, downloads/    notebook byproducts
```

## 3. Requirements

| | Minimum | Notes |
|---|---|---|
| Python | 3.10+ | The code uses `X \| None` type syntax. Tested with 3.12. |
| OS | Linux, macOS, or Windows (WSL recommended) | Commands below use a POSIX shell. |
| RAM | 16 GB | Converting WiSig `ManySig.pkl` (2.3 GB pickle) needs several GB at peak. ORACLE converts one recording at a time. |
| Disk | ≈ 65 GB for everything | ORACLE dataset1 is ≈ 58 GB raw; WiSig ManySig ≈ 2.3 GB; converted folders 0.2–0.8 GB each. |
| GPU | Optional | Any CUDA GPU speeds up training and the robustness suite. Without one locally, use the [notebooks](#7-training-on-a-remote-gpu-with-the-notebooks) on Colab/Kaggle/a lab server. |

## 4. Installation

```bash
git clone https://github.com/crexpoxjr/darf-rf-fingerprinting.git
cd darf-rf-fingerprinting

python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install the PyTorch build that matches your CUDA driver **before** the line above, using
the selector at <https://pytorch.org/get-started/locally/>. Then check:

```bash
python -c "import torch; print(torch.__version__, 'CUDA available:', torch.cuda.is_available())"
python test_dataset.py             # prints one toy sample dict {x, y, metadata}; no dataset needed
```

## 5. Getting the datasets

Raw datasets are **not** in the repository. Download them yourself, after checking each dataset's license and
access terms, and place them exactly as shown, because the configs point at these paths.

### 5.1 ORACLE dataset1 (≈ 58 GB)

Source: GENESYS Lab, Northeastern University: <https://genesys-lab.org/oracle>. Use **dataset1** (the raw
over-the-air recordings, `KRI-16Devices-RawData`).

```
src/datasets/ORACLE/dataset1/neu_m044q5210/KRI-16Devices-RawData/
    2ft/  8ft/  14ft/  20ft/  26ft/  32ft/        ← each: 16 devices × 2 runs × (.sigmf-meta + .sigmf-data)
```

Details, including why the files are read as complex128 even though the metadata says `cf32`, are in
[`src/datasets/ORACLE_DATASET_README.md`](src/datasets/ORACLE_DATASET_README.md).

### 5.2 WiSig (ManySig ≈ 2.3 GB, SingleDay ≈ 1.8 GB)

Source: UCLA CORES Lab: <https://cores.ee.ucla.edu/downloads/datasets/wisig/> (the page also links the authors'
example scripts). Download the pickled subsets and place them as:

```
src/datasets/WiSig/ManySig.pkl      ← used by all WiSig configs (6 tx, 12 rx, 4 capture days, 2 equalization modes)
src/datasets/WiSig/SingleDay.pkl    ← optional; one capture day, so the cross-day test is skipped
```

## 6. Reproducing the experiments (local machine)

All commands run from the repository root with the virtual environment active. Every experiment is fully described by
its YAML config.

### Step 1: Convert and validate a dataset (optional but recommended)

Training converts automatically, but converting first lets you inspect the data before spending compute:

```bash
# ORACLE: writes datasets/oracle/ with the settings from configs/1dcnn.yaml
python oracle_dataset_runner.py --config configs/1dcnn.yaml --test-loader
python validate_oracle_dataset.py --dataset-dir datasets/oracle --report oracle_report.txt

# Any config (ORACLE or WiSig): convert exactly as training would, then stop
python -m src.training.train --config configs/wisig_1dcnn.yaml --prepare-only
python validate_oracle_dataset.py --dataset-dir datasets/wisig
```

### Step 2: Train

```bash
python -m src.training.train --config configs/1dcnn.yaml               # E1: ORACLE, 1D CNN
python -m src.training.train --config configs/multi_1dcnn.yaml         # E2: ORACLE, I/Q+mag+phase CNN
python -m src.training.train --config configs/oracle_hypernea_proto.yaml  # E6: ORACLE, neuroevolution prototype
python -m src.training.train --config configs/wisig_1dcnn.yaml         # E4 baseline: WiSig, 1D CNN
python -m src.training.train --config configs/wisig_multi_1dcnn.yaml   # WiSig, multi-channel CNN
python -m src.training.train --config configs/wisig_hypernea_proto.yaml   # WiSig, neuroevolution prototype
python -m src.training.train --config configs/oracle_hypernea_hybrid.yaml # ORACLE, prototype trained by gradient descent
python -m src.training.train --config configs/wisig_hypernea_hybrid.yaml  # WiSig, prototype trained by gradient descent
python -m src.training.train --config configs/oracle_hypernea_conv.yaml   # ORACLE, CPPN-generated conv kernels
python -m src.training.train --config configs/wisig_hypernea_conv.yaml    # WiSig, CPPN-generated conv kernels
```

| Config | Dataset | Model / input | Converted data written to | Results written to |
|---|---|---|---|---|
| `1dcnn.yaml` | ORACLE (8 of 16 devices) | `cnn1d`, `[2, 512]` | `datasets/oracle/` | `results/1dcnn/` |
| `multi_1dcnn.yaml` | ORACLE (8 devices) | `cnn1d_multi`, `[4, 512]` | `datasets/oracle/` (shared with `1dcnn.yaml`) | `results/oracle_multi_1dcnn/` |
| `oracle_hypernea_proto.yaml` | ORACLE (8 devices) | `hypernea_proto`, `[2, 512]` | `datasets/oracle/` (shared with `1dcnn.yaml`) | `results/oracle_hypernea_proto/` |
| `wisig_1dcnn.yaml` | WiSig ManySig (6 devices) | `cnn1d`, `[2, 256]` | `datasets/wisig/` | `results/wisig_1dcnn/` |
| `wisig_multi_1dcnn.yaml` | WiSig ManySig | `cnn1d_multi`, `[4, 256]` | `datasets/wisig/` (shared with the line above) | `results/wisig_multi_1dcnn/` |
| `wisig_hypernea_proto.yaml` | WiSig ManySig | `hypernea_proto`, `[2, 256]` | `datasets/wisig/` (shared) | `results/wisig_hypernea_proto/` |
| `oracle_hypernea_hybrid.yaml` | ORACLE (8 devices) | `hypernea_hybrid`, `[2, 512]` | `datasets/oracle/` (shared) | `results/oracle_hypernea_hybrid/` |
| `wisig_hypernea_hybrid.yaml` | WiSig ManySig | `hypernea_hybrid`, `[2, 256]` | `datasets/wisig/` (shared) | `results/wisig_hypernea_hybrid/` |
| `oracle_hypernea_conv.yaml` | ORACLE (8 devices) | `hypernea_conv`, `[4, 512]` | `datasets/oracle/` (shared with `1dcnn.yaml`) | `results/oracle_hypernea_conv/` |
| `wisig_hypernea_conv.yaml` | WiSig ManySig | `hypernea_conv`, `[4, 256]` | `datasets/wisig/` (shared with `wisig_multi_1dcnn.yaml`) | `results/wisig_hypernea_conv/` |
| `wisig_multi_1dcnn_matched.yaml` | WiSig ManySig | `cnn1d_multi` trained with the `hypernea_conv` recipe (control) | `datasets/wisig/` (shared) | `results/wisig_multi_1dcnn_matched/` |
| `wisig_hypernea_conv_raw.yaml` | WiSig ManySig | `hypernea_conv` with raw kernel coordinates (ablation) | `datasets/wisig/` (shared) | `results/wisig_hypernea_conv_raw/` |

All models of one dataset share one converted folder and split manifest, so their numbers are directly comparable.

> **Conversion runs on every training run** when `dataset.path` points at raw data. To reuse an existing converted
> folder (faster, and guarantees an identical split), copy the config and set both `dataset.path` and
> `dataset.output_dir` to that folder, e.g. `datasets/wisig`. The notebooks do this automatically.

> **Use small test runs first.** Copy a config, set `training.epochs: 2` (or `neuroevolution.generations: 2`) and a
> different `training.output_dir`, and run it before the full experiment.

### Step 3: Robustness evaluation

```bash
python -m src.evaluation.robustness_suite --results-dir results/wisig_1dcnn
# quicker variant: perturb at most 4000 windows and retrain cross-domain models for 10 epochs
python -m src.evaluation.robustness_suite --results-dir results/wisig_1dcnn \
    --max-eval-samples 4000 --cross-split-epochs 10
```

The report is written to `results/<run>/robustness_report.json`; see [section 10](#10-the-robustness-suite).

### Step 4: Compare runs

`notebooks/02_gpu_training_and_baselines.ipynb` (section 3) and `notebooks/03_gpu_robustness_and_plots.ipynb`
(section 4) build the comparison tables (accuracy, macro-F1, parameters, latency, worst-case augmented accuracy,
adversarial and cross-domain accuracy) and save them as CSV under `results/`. They also run locally on CPU.

## 7. Training on a remote GPU with the notebooks

The notebooks call the same scripts as section 6, so a notebook run produces exactly the same artifacts as a terminal
run. They add GPU detection, data staging, per-machine config copies, environment logging, and packaging of results
for download.

| Notebook | Purpose |
|---|---|
| `01_gpu_setup_and_dataset_sanity.ipynb` | Clone/locate repo, install deps, verify the GPU, stage data, optional raw conversion, class balance, split-leakage check, receiver/day/distance coverage, signal plots, package a converted dataset |
| `02_gpu_training_and_baselines.ipynb` | Train any set of experiments (with a quick smoke-test mode), record `environment.json`, build the baseline table (accuracy, macro-F1, parameters, latency), show confusion matrices and curves, download results |
| `03_gpu_robustness_and_plots.ipynb` | Run the robustness suite on trained runs, plot robustness curves, build the worst-case/adversarial/cross-domain comparison table, download results |

### 7.1 Recommended workflow (hosted GPUs: Colab or Kaggle)

Hosted GPUs have limited disk and RAM, so convert once on a machine that has the raw data and upload only the converted
folder (0.2–0.8 GB):

```bash
# On the machine with the raw data
python -m src.training.train --config configs/wisig_1dcnn.yaml --prepare-only
tar -czf wisig.tar.gz -C datasets wisig            # → upload wisig.tar.gz to Google Drive or a Kaggle Dataset
```

1. **Push your code** to GitHub. The notebooks `git clone` the repository, so uncommitted local changes are not
   visible remotely. To use a fork or branch, edit `REPO_URL` / `REPO_BRANCH` in the settings cell.
2. **Open the notebook on a GPU runtime.**
   * *Colab:* File → Open notebook → GitHub (or Upload) → `notebooks/01_...ipynb`; Runtime → Change runtime type → GPU.
   * *Kaggle:* File → Import notebook; Settings → Accelerator → GPU **and** Settings → Internet → On.
3. **Edit the settings cell** (identical at the top of all three notebooks):
   ```python
   DATA_MODE   = "converted"
   DATA_SOURCE = "/content/drive/MyDrive/darf/wisig.tar.gz"   # Kaggle: "/kaggle/input/<dataset>/wisig.tar.gz"
   PERSIST_DIR = "/content/drive/MyDrive/darf/results"        # optional: where result archives are copied
   ```
4. **Run notebook 01** to check the data, then **notebook 02** with `QUICK_TEST = True`, then `QUICK_TEST = False`
   for the real runs, then **notebook 03**.
5. **Download the results.** Each notebook ends by packing results into `exports/*.tar.gz`, copying them to
   `PERSIST_DIR`, and (on Colab) downloading them. Extract the archive in your local repo root to merge the runs into
   `results/`.

> **Colab gives each notebook its own temporary VM.** Files created in notebook 01 are gone in notebook 02. That is
> why all three notebooks start with the same idempotent setup section and why results should go to Drive.

### 7.2 University / lab / cloud JupyterLab server

```bash
# on the GPU server (once)
git clone https://github.com/crexpoxjr/darf-rf-fingerprinting.git && cd darf-rf-fingerprinting
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
jupyter lab --no-browser --port 8888

# on your laptop
ssh -L 8888:localhost:8888 <user>@<server>        # then open http://localhost:8888 (token from the server log)
```

Open the notebooks from the repo's `notebooks/` folder; the setup cell finds the repository automatically. If the raw
data already lives on the server, use `DATA_MODE = "oracle_raw"` / `"wisig_pickle"` with its path, or `"local"` if it
is already inside the repo. On multi-GPU machines set `GPU_INDEX`. In VS Code you can instead connect to the server
with *Select Kernel → Existing Jupyter Server*.

### 7.3 `DATA_MODE` options

| `DATA_MODE` | `DATA_SOURCE` | Effect |
|---|---|---|
| `converted` | URL/path to `.tar.gz`/`.zip` (or folder) of a converted dataset | Extracted into `datasets/`; generated configs point at it, so no conversion happens and the split manifest is reused |
| `wisig_pickle` | URL/path to `ManySig.pkl` or `SingleDay.pkl` | Linked into `src/datasets/WiSig/`; converted at training time |
| `oracle_raw` | Folder containing `KRI-16Devices-RawData/` | Linked to `src/datasets/ORACLE/dataset1/neu_m044q5210` |
| `local` | (ignored) | Data already inside the repository |

## 8. Configuration reference

```yaml
dataset:
  name: oracle | wisig                 # which converter to use
  path: <raw data or converted folder> # raw: src/datasets/ORACLE/... or src/datasets/WiSig/ManySig.pkl
  output_dir: datasets/<name>          # where converted X.npy/y.npy/manifest are written (default datasets/<name>)
  window_length: 512                   # samples per window (WiSig windows are 256 long; smaller values truncate)
  stride: 256                          # ORACLE only; default window_length // 2 (50 % overlap)
  channels: 2 | 4                      # 2 = I,Q; 4 = I,Q,magnitude,phase (computed on the fly)
  channel_mode: iq | iqmp              # descriptive label; `channels` is what is actually used
  max_classes: 8                       # keep the first N devices encountered (defaults to model.classes)
  max_windows_per_recording: 1028      # cap per source recording, evenly spaced (alias: max_windows_per_source)
  output_dtype: float32 | float64      # storage dtype of converted I/Q
  max_dataset_gib: 8.0                 # ORACLE: abort if the uncapped estimate exceeds this
  normalize: true                      # I/Q: per-window z-score over both channels (keeps the I/Q gain ratio);
                                       # 4 channels add |r| / RMS(|r|) and angle(r) / pi (src/datasets/features.py)
  split:
    protocol: grouped_stratified_by_label_and_distance   # see below
    train: 0.7
    val: 0.1
    test: 0.2
  batch_size: 32
  seed: 42                             # seeds Python, NumPy, PyTorch and the split

model:
  name: cnn1d | cnn1d_multi | hypernea_proto | hypernea_hybrid | hypernea_conv
  classes: 8                           # informational: the dataset's class count is used if they differ
  in_channels: 2                       # must be 4 for cnn1d_multi; 4 recommended for hypernea_conv
  window_size: 512                     # hypernea_proto / hypernea_hybrid: must equal window_length
  hidden_size: 32                      # hypernea_proto / hypernea_hybrid: hidden units in the generated network
  cppn_hidden: 24                      # hypernea_*: CPPN width (hypernea_conv default 48)
  init_checkpoint: results/<run>/<model>.pt   # hypernea_hybrid / hypernea_conv, optional: start from a saved genome
  conv_channels: [32, 64, 128]         # hypernea_conv only
  kernel_sizes: [7, 5, 3]              # hypernea_conv only
  coord_encoding: fourier              # hypernea_conv only: raw | fourier (sin/cos features of kernel coordinates)
  fourier_features: 16                 # hypernea_conv only: number of random frequencies
  fourier_scale: 3.0                   # hypernea_conv only: std of the random frequencies
  channel_embedding_dim: 0             # hypernea_conv only: learned per-channel codes fed to the CPPN (0 = off)
  head_hidden: 128                     # hypernea_conv only: width of the trained classifier head
  dropout: 0.25                        # hypernea_conv only

training:
  learning_rate: 0.003                 # gradient-trained models
  epochs: 40                           # gradient-trained models; also the default retraining length in the robustness suite
  output_dir: results/<run>
  # Optional gradient-training settings (defaults reproduce the original loop exactly):
  optimizer: adam                      # adam | adamw
  weight_decay: 0.0
  lr_schedule: none                    # none | cosine (linear warm-up, then cosine decay to 0, stepped per batch)
  warmup_epochs: 0
  label_smoothing: 0.0
  select_best: false                   # true: keep the epoch with the best validation macro-F1 (uses the val split)
  early_stopping_patience: null        # with select_best: stop after N epochs without improvement
  method: neuroevolution               # set automatically for hypernea_proto
  neuroevolution:                      # hypernea_proto only
    population_size: 16
    generations: 20
    elite_fraction: 0.25
    mutation_std: 0.10
    crossover_rate: 0.35
    eval_batches: 8                    # training batches sampled per generation to score genomes (null = all)
    val_batches: 8                     # validation batches sampled per generation (null = all)
    seed_rotation: true                # draw a new sampling seed every generation (false = same windows every generation)
    overfit_penalty: 0.5               # λ in: fitness = train_acc − λ·max(0, train_acc − val_acc); 0 disables
```

### Neuroevolution: seed rotation, the overfitting penalty, and the hybrid model

* **Dynamic seed rotation.** Each generation derives a fresh seed from `(dataset.seed, generation)` and uses it to
  sample the training and validation windows that generation is scored on. All candidates in a generation are scored
  on the *same* windows, so their fitness values are comparable, and the windows change every generation, so no genome
  can specialise on a fixed subset. The seeds are stored in `metrics.json` (`training.evolution.generation_seeds`), so
  a run is still exactly reproducible. Set `seed_rotation: false` to reuse one sample for the whole run (useful as an
  ablation).
* **Overfitting penalty.** `fitness = train_acc − λ · max(0, train_acc − val_acc)`, where `val_acc` is measured on the
  manifest's **validation** split (never the test split). With λ = 0 fitness is plain training accuracy; with λ = 1 it
  equals validation accuracy whenever a genome overfits. Because validation data now influences which genome is
  selected, quote the prototype's **test-only** metrics (`metrics.json → partitions.test`). The penalty is off when a
  config has no validation split, and during the robustness suite's cross-receiver/cross-day retraining.
* **`hypernea_hybrid`.** Identical CPPN and substrate to `hypernea_proto` (771 genome numbers generating every weight),
  but the CPPN is trained by back-propagation with Adam: the loss gradient flows through the generated weights into the
  CPPN. The proto and hybrid configs share one converted folder and split, so comparing them isolates the optimiser
  (evolution vs gradient descent). With `model.init_checkpoint` the hybrid starts from an evolved genome
  (evolve, then fine-tune).

### The convolutional variant (`hypernea_conv`)

`hypernea_hybrid` **underfits** WiSig: training and test accuracy are both ≈ 0.53 (6 transmitters, chance 0.17). When
train and test agree, the model cannot represent the problem; regularisation and longer training do not help. Its
substrate is a dense layer on flattened raw I/Q, which has no translation invariance and is scrambled by each
packet's random phase. The multi-channel CNN reaches ≈ 0.85 on the same data.

`hypernea_conv` keeps the indirect encoding but moves it to the convolution kernels. It has the same three conv blocks
and classifier head as `cnn1d_multi`, but one shared CPPN generates every kernel element from its coordinates
(layer, output channel, input channel, tap). Each generated kernel is standardised and He-scaled, so training starts
well conditioned whatever the CPPN outputs. BatchNorm and the classifier head are trained directly. The WiSig config
shares `datasets/wisig` with `wisig_multi_1dcnn.yaml`, so the two models are compared on the same split.

**Fourier coordinate features matter more than CPPN size.** With raw coordinates, the CPPN sees channel indices as
smooth numbers, so neighbouring channels receive near-identical kernels: at initialisation the 64 second-layer filters
have a mean |cosine similarity| of 0.73. Appending sin/cos features of random projections of the coordinates
(`coord_encoding: fourier`, after Tancik et al., 2020) drops that to 0.13, and the model learns far more. This is the
classic weakness of indirect encodings on irregular patterns (Clune et al., 2011). A 4-epoch probe on WiSig, with
identical settings and split:

| `hypernea_conv` variant | Genome size | Train acc | Test-only acc |
|---|---|---|---|
| raw coordinates (`cppn_hidden: 48`) | 2,737 | 0.574 | 0.577 |
| raw coordinates, `cppn_hidden: 96` | 10,081 | 0.536 | 0.565 |
| **Fourier coordinates** (config default) | 4,273 | 0.770 | **0.730** |
| Fourier + `channel_embedding_dim: 8` | 7,633 | 0.786 | 0.721 |

With Fourier features, the 4,273-number genome generates all 35,712 kernel weights.

**Paper results on WiSig ManySig** (capture-grouped split, 33,792 test windows; 3 seeds, 42/43/44, on one Colab T4;
mean ± std of test accuracy, full configs with early stopping):

| Model | Train acc | Test acc | ORACLE test acc |
|---|---|---|---|
| `cnn1d` | 0.967 | 0.803 ± 0.016 | 0.240 ± 0.026 |
| `cnn1d_multi` (direct kernels) | 0.993 | 0.913 ± 0.011 | 0.125 (chance) |
| `cnn1d_multi`, `hypernea_conv` training recipe (`wisig_multi_1dcnn_matched.yaml`) | 0.997 | 0.918 ± 0.009 | – |
| `hypernea_proto` (evolved dense substrate) | 0.313 | 0.298 ± 0.022 | 0.122 |
| `hypernea_hybrid` (dense substrate, Adam) | 0.565 | 0.518 ± 0.052 | 0.121 |
| `hypernea_conv`, raw coordinates | 0.964 | 0.882 ± 0.016 | – |
| **`hypernea_conv`, Fourier coordinates** | 0.994 | **0.929 ± 0.006** | 0.125 (chance) |

With full training, raw coordinates also learn; Fourier features add about 4.7 points and reduce the spread. A
seed-42 sweep of the Fourier scale (1, 3, 10) and frequency count (8, 16, 32) stays between 0.917 and 0.952. A
window-level random split inflates `cnn1d_multi` on WiSig from 0.913 to 0.991. On ORACLE the four-channel models do not
fit even the training windows, under either split (open issue, see Known limitations). `paper/tools/collect_values.py`
regenerates every number from `results/`.

**Split protocols.** In every grouped protocol, all windows from one *source recording* go to the same split
(ORACLE: one SigMF file; WiSig: one transmitter/receiver/day *capture*, i.e. both equalization blocks together,
because WiSig's equalized block is a processed copy of the same 256 samples). `python -m src.datasets.resplit`
re-assigns the split of an existing converted folder from its manifest, without the raw data; with
`--protocol random_by_window` it builds the leaky window-level split used for the leakage ablation.

| Protocol | Behaviour |
|---|---|
| `random_by_window` | Window-level random split. Recordings leak across splits; use for debugging only. |
| `grouped_by_source_file` / `grouped_stratified_by_label` | Per transmitter, shuffle its recordings and assign them to train/val/test by ratio. |
| `grouped_stratified_by_label_and_distance` | ORACLE: for each transmitter and distance, one run goes to train and the other to val/test, so every distance is seen in training. WiSig has no distance, so this falls back to `grouped_stratified_by_label`. |

`train.py` trains on `train`, reports its headline metrics on `val` + `test` combined, and also stores each split
separately under `partitions` in `metrics.json` (see [section 12](#12-known-limitations-and-open-items)). With
`select_best: true` the validation split chooses the checkpoint, so quote `partitions.test` for those runs.

## 9. What every run saves

`results/<run>/` contains:

| File | Content |
|---|---|
| `config.yaml` | The exact config used (after any automatic adjustments) |
| `metrics.json` | Accuracy, macro-F1, per-class precision/recall, confusion matrix, classification report (all on val + test), `partitions` (accuracy and macro-F1 on val and on test separately), dataset metadata, training summary (for evolution: fitness formula, per-generation seeds, best train/val accuracy and gap), seed, git commit, device, training accuracy |
| `confusion_matrix.png` / `.csv` | Rows = true device, columns = predicted device |
| `training_curves.png` | Loss per epoch (CNN, hybrid) or, per generation, the best genome's fitness, training accuracy and validation accuracy (neuroevolution) |
| `split_manifest.json` | Per-window split assignment and metadata (copied from the converted dataset) |
| `<model>.pt` | Final model weights (`state_dict`) |
| `environment.json` | *(notebook runs)* platform, GPU, CUDA/PyTorch versions, `pip freeze`, git commit and dirty flag |
| `robustness_report.json`, `robustness_curves.png` | *(after section 10 / notebook 03)* |

## 10. The robustness suite

`python -m src.evaluation.robustness_suite --results-dir results/<run> [options]`

| Test | Settings | Re-trains? |
|---|---|---|
| AWGN SNR sweep | clean, 30, 20, 10, 5, 0 dB (relative to each window's power) | no |
| Carrier-frequency offset | 0, 0.0005, 0.001, 0.0025, 0.005 cycles/sample (× 5 MHz ⇒ 0–25 kHz at ORACLE's rate) | no |
| Phase rotation | static 0/15/30/60/90°, random uniform ±180° per window | no |
| Timing offset | integer shifts ±4, ±8 samples (zero-filled); fractional delays 0.25, 0.5, 1.0 (linear interpolation) | no |
| Fading / multipath | Rayleigh flat, Rician flat (K = 5), 3-tap multipath (delays 0/1/3, gains 1/0.45/0.2), power-normalized | no |
| Cross-receiver split | hold out 30 % of receivers (`--cross-receiver-holdout-ratio`) | **yes** |
| Cross-day split | train on earlier capture days, test on the last ≈30 % of days | **yes** |
| Adversarial | FGSM and PGD (5 steps, α = 0.005), L∞ budget ε = 0.02 on the raw (pre-normalization) I/Q tensor | no |

> **The adversarial budget ε is in raw I/Q units, so its strength depends on the dataset.** Converted WiSig windows have
> a raw standard deviation of ≈ 0.5, which makes ε = 0.02 a small perturbation. ORACLE windows have ≈ 0.01, which
> makes the same ε about twice the signal itself. Do not compare FGSM/PGD numbers across datasets without rescaling ε
> (for example, as a fraction of each window's RMS).

Options: `--partition {eval,val,test,train}`, `--max-eval-samples N` (seeded random subset), `--cross-split-epochs N`, `--batch-size N`,
`--seed N`, `--config <override>`, `--output <path>`. Cross-receiver/day tests are skipped when the metadata does not
exist (ORACLE has one receiver; WiSig SingleDay has one day).

## 11. Reproducibility checklist

* [ ] Run from a clean git state; `metrics.json` records the commit, and notebook runs also record a dirty flag.
* [ ] Keep `dataset.seed` fixed. It seeds the split, NumPy, Python, and PyTorch.
* [ ] Compare models only on the **same converted folder** (same `split_manifest.json`) and the same evaluation script.
* [ ] Archive `results/<run>/` together with the config, manifest, and environment.
* [ ] Report the dataset, split protocol, and perturbation next to every number.
* [ ] Use "temporal drift proxy" for cross-day results, and "HyperNEAT-inspired" for the prototype.

## 12. Known limitations and open items

These are honest notes about the current state of the code, ordered roughly by impact on results:

* **Best-validation checkpointing.** Every gradient-trained config sets `training.select_best: true` (best validation
  macro-F1, early stopping after 15 stale epochs). Headline metrics cover `val` + `test` combined, so quote
  `partitions.test` whenever validation data guided training (select_best or the neuroevolution overfitting penalty).
* **`hypernea_conv` is gradient-trained only.** Its genome API (`get_genome` / `set_genome`) is compatible with
  `evolve_model`, but evolving its CPPN, with a trained head, is not wired up yet.
* **`hypernea_conv` is slower than `cnn1d_multi`.** The CPPN is re-run over all 35,712 kernel coordinates on every
  training batch, so an epoch takes several times longer. Use a GPU (notebook 02) for full-length runs.
* **ORACLE is near chance on held-out recordings.** All models, and a logistic regression on hand-crafted features
  (DC offset, I/Q gain/phase imbalance, CFO), stay close to 1/8 when tested on the other recording of each
  transmitter and distance, and the 4-channel CNNs do not even fit the training set, even with a window-level split. The raw decoding (complex128),
  labels, and splits were checked. Treat ORACLE numbers as an open problem, not as a model ranking.
* **No held-out-distance split for ORACLE (E3).** The ORACLE protocol trains on every distance.
* **Expected calibration error (ECE) is not computed yet**, so the plan's fitness term `calibration_penalty` is not
  available.
* **Neuroevolution fitness uses accuracy only** (training accuracy minus the overfitting penalty). It does not yet
  use macro-F1, worst-case augmented accuracy, latency, or parameter penalties as proposed in the plan. The best genome
  is still the maximum over generations of a sampled score, so `best_fitness` is mildly optimistic; judge it by the
  test-only metrics.
* **Adversarial ε is not normalized per dataset** (see section 10), so FGSM/PGD results are only comparable within one dataset.
* **Conversion repeats on every run** when `dataset.path` is raw data (see section 6).
* **`tests/` is empty.** Unit tests for windowing, augmentations, metrics, and split leakage are planned.
* **Seeds, not splits.** Reported deviations cover 3 training seeds on one fixed split; split-to-split variance is not measured.

## 13. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `... dataset path does not exist` | The raw data is not where `dataset.path` says. See section 5, or use a converted folder. |
| `MemoryError: Estimated converted dataset is too large` | ORACLE without a window cap: set `max_windows_per_recording`, increase `stride`, or lower `max_classes`. |
| `RF_CNN_MULTI expects 4 input channels` | Set `dataset.channels: 4` and `model.in_channels: 4` for `cnn1d_multi`. |
| `Warning: model.classes=8 does not match dataset classes=6` | Harmless: WiSig ManySig has only 6 transmitters, and the dataset count is used. Set `model.classes: 6` to silence it. |
| `Note: no validation data available; overfitting penalty disabled` | The converted folder has no `val` split (e.g. `split.val: 0`, or a split given as a single number). Add a validation ratio, or set `overfit_penalty: 0` to silence it. |
| `... is not a HyperNEA checkpoint` | `model.init_checkpoint` must point at a `hypernea_proto.pt` / `hypernea_hybrid.pt` trained with the same `cppn_hidden`. |
| `... is not a hypernea_conv checkpoint` | For `hypernea_conv`, `init_checkpoint` must be a `hypernea_conv.pt` with the same `cppn_hidden`. |
| `Note: select_best needs a validation split` | The converted folder has no `val` windows; checkpoint selection is skipped and the final epoch is saved. |
| A single class / 1×1 confusion matrix | Only one device was converted; check `dataset.path` and `max_classes`. |
| Notebook: "No CUDA GPU visible" | Colab: Runtime → Change runtime type → GPU. Kaggle: Settings → Accelerator → GPU. |
| Notebook: `git clone` fails on Kaggle | Turn on Settings → Internet. Private repos need a token in `REPO_URL`. |
| Notebook 03 skips a run | The run's dataset folder is not on this machine; stage the same converted archive with `DATA_MODE="converted"`. |

## 14. References

Starting points for the topics this codebase touches. Verify details against the publisher's version before citing.

**RF fingerprinting / specific emitter identification**

* Q. Xu, R. Zheng, W. Saad, Z. Han, "Device Fingerprinting in Wireless Networks: Challenges and Opportunities," *IEEE Communications Surveys & Tutorials*, 2016.
* N. Soltanieh, Y. Norouzi, Y. Yang, N. C. Karmakar, "A Review of Radio Frequency Fingerprinting Techniques," *IEEE Journal of Radio Frequency Identification*, 2020.
* A. Jagannath, J. Jagannath, P. S. P. V. Kumar, "A Comprehensive Survey on Radio Frequency (RF) Fingerprinting: Traditional Approaches, Deep Learning, and Open Challenges," *Computer Networks*, 2022.
* S. Riyaz, K. Sankhe, S. Ioannidis, K. Chowdhury, "Deep Learning Convolutional Neural Networks for Radio Identification," *IEEE Communications Magazine*, 2018.
* K. Merchant, S. Revay, G. Stantchev, B. Nousain, "Deep Learning for RF Device Fingerprinting in Cognitive Communication Networks," *IEEE Journal of Selected Topics in Signal Processing*, 2018.
* F. Restuccia et al., "DeepRadioID: Real-Time Channel-Resilient Optimization of Deep Learning-based Radio Fingerprinting Algorithms," *ACM MobiHoc*, 2019.
* G. Shen, J. Zhang, A. Marshall, J. R. Cavallaro, "Towards Scalable and Channel-Robust Radio Frequency Fingerprint Identification for LoRa," *IEEE Transactions on Information Forensics and Security*, 2022.

**Datasets and data formats**

* K. Sankhe, M. Belgiovine, F. Zhou, S. Riyaz, S. Ioannidis, K. Chowdhury, "ORACLE: Optimized Radio clAssification through Convolutional neuraL nEtworks," *IEEE INFOCOM*, 2019. Dataset: <https://genesys-lab.org/oracle>
* K. Sankhe et al., "No Radio Left Behind: Radio Fingerprinting Through Deep Learning of Physical-Layer Hardware Impairments," *IEEE Transactions on Cognitive Communications and Networking*, 2020.
* A. Al-Shawabka et al., "Exposing the Fingerprint: Dissecting the Impact of the Wireless Channel on Radio Fingerprinting," *IEEE INFOCOM*, 2020.
* S. Hanna, S. Karunaratne, D. Cabric, "WiSig: A Large-Scale WiFi Signal Dataset for Receiver and Channel Agnostic RF Fingerprinting," *IEEE Access*, 2022. Dataset: <https://cores.ee.ucla.edu/downloads/datasets/wisig/>
* SMoRFFI: same-model Wi-Fi RF fingerprinting dataset and framework (arXiv; see the project plan's link). Planned optional stress test.
* B. Hilburn et al., "SigMF: The Signal Metadata Format," *GNU Radio Conference*, 2018. <https://sigmf.org>
* L. Boegner et al., "Large Scale Radio Frequency Signal Classification," arXiv:2207.09918, 2022 (TorchSig). <https://github.com/TorchDSP/torchsig>

**Deep learning on raw I/Q and sequence models**

* T. O'Shea, J. Corgan, T. C. Clancy, "Convolutional Radio Modulation Recognition Networks," *EANN*, 2016 (arXiv:1602.04105).
* T. O'Shea, J. Hoydis, "An Introduction to Deep Learning for the Physical Layer," *IEEE Transactions on Cognitive Communications and Networking*, 2017 (arXiv:1702.00832).
* S. Bai, J. Z. Kolter, V. Koltun, "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling," arXiv:1803.01271, 2018 (TCNs; optional model in the plan).
* S. Ioffe, C. Szegedy, "Batch Normalization," *ICML*, 2015 (arXiv:1502.03167).
* D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization," *ICLR*, 2015 (arXiv:1412.6980).
* I. Loshchilov, F. Hutter, "Decoupled Weight Decay Regularization," *ICLR*, 2019 (arXiv:1711.05101). AdamW.
* I. Loshchilov, F. Hutter, "SGDR: Stochastic Gradient Descent with Warm Restarts," *ICLR*, 2017 (arXiv:1608.03983). Cosine schedule.
* C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna, "Rethinking the Inception Architecture for Computer Vision," *CVPR*, 2016 (arXiv:1512.00567). Label smoothing.
* S. Qiao, H. Wang, C. Liu, W. Shen, A. Yuille, "Micro-Batch Training with Batch-Channel Normalization and Weight Standardization," arXiv:1903.10520, 2019. Weight standardization.

**Robustness, adversarial examples, calibration**

* D. Hendrycks, T. Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations," *ICLR*, 2019 (arXiv:1903.12261).
* I. Goodfellow, J. Shlens, C. Szegedy, "Explaining and Harnessing Adversarial Examples," *ICLR*, 2015 (arXiv:1412.6572). FGSM.
* A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu, "Towards Deep Learning Models Resistant to Adversarial Attacks," *ICLR*, 2018 (arXiv:1706.06083). PGD.
* M. Sadeghi, E. G. Larsson, "Adversarial Attacks on Deep-Learning Based Radio Signal Classification," *IEEE Wireless Communications Letters*, 2019.
* C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On Calibration of Modern Neural Networks," *ICML*, 2017 (arXiv:1706.04599). ECE.

**Neuroevolution, indirect encodings, architecture search**

* K. O. Stanley, R. Miikkulainen, "Evolving Neural Networks through Augmenting Topologies," *Evolutionary Computation*, 2002 (NEAT).
* K. O. Stanley, "Compositional Pattern Producing Networks: A Novel Abstraction of Development," *Genetic Programming and Evolvable Machines*, 2007 (CPPNs).
* K. O. Stanley, D. B. D'Ambrosio, J. Gauci, "A Hypercube-Based Encoding for Evolving Large-Scale Neural Networks," *Artificial Life*, 2009 (HyperNEAT).
* T. Salimans, J. Ho, X. Chen, S. Sidor, I. Sutskever, "Evolution Strategies as a Scalable Alternative to Reinforcement Learning," arXiv:1703.03864, 2017.
* F. P. Such et al., "Deep Neuroevolution: Genetic Algorithms Are a Competitive Alternative for Training Deep Neural Networks for Reinforcement Learning," arXiv:1712.06567, 2017.
* M. Tancik et al., "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains," *NeurIPS*, 2020 (arXiv:2006.10739). The `coord_encoding: fourier` option.
* J. Clune, K. O. Stanley, R. T. Pennock, C. Ofria, "On the Performance of Indirect Encoding Across the Continuum of Regularity," *IEEE Transactions on Evolutionary Computation*, 2011. Why CPPN-generated weights struggle with irregular patterns.
* D. Ha, A. Dai, Q. V. Le, "HyperNetworks," *ICLR*, 2017 (arXiv:1609.09106). Generating network weights (including conv kernels) with a second network, trained by gradient descent; the closest relative of `hypernea_conv`.
* E. Real, A. Aggarwal, Y. Huang, Q. V. Le, "Regularized Evolution for Image Classifier Architecture Search," *AAAI*, 2019 (arXiv:1802.01548).
* L. Li, A. Talwalkar, "Random Search and Reproducibility for Neural Architecture Search," *UAI*, 2019 (arXiv:1902.07638). Random-search baseline (E7).
* T. Elsken, J. H. Metzen, F. Hutter, "Neural Architecture Search: A Survey," *JMLR*, 2019 (arXiv:1808.05377).
