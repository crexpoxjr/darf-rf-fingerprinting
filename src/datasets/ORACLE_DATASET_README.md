# ORACLE dataset1: notes and conversion guide

This project uses **ORACLE dataset1** (`KRI-16Devices-RawData`) from the GENESYS Lab at Northeastern University
([genesys-lab.org/oracle](https://genesys-lab.org/oracle)). Check the access terms on that page before downloading.

## What the data is

| Property | Value |
|---|---|
| Transmitters | 16 bit-similar Ettus USRP X310 radios (the classes; IDs such as `3123D52`) |
| Receiver | One fixed Ettus USRP B210 |
| Signal | Over-the-air IEEE 802.11a WiFi frames |
| Centre frequency / sample rate | 2.45 GHz / 5 MS/s |
| Distances in the copy used here | 2, 8, 14, 20, 26, 32 ft (one folder each) |
| Runs | 2 recordings per transmitter per distance → 32 recordings per folder, 192 total |
| Format | [SigMF](https://sigmf.org): a `.sigmf-meta` JSON file plus a `.sigmf-data` binary file per recording |
| Size on disk | ≈ 58 GB |

## Expected folder layout

```
src/datasets/ORACLE/dataset1/neu_m044q5210/
└── KRI-16Devices-RawData/
    ├── 2ft/
    │   ├── WiFi_air_X310_3123D52_2ft_run1.sigmf-meta
    │   ├── WiFi_air_X310_3123D52_2ft_run1.sigmf-data
    │   └── ...
    ├── 8ft/
    └── ...
```

The converter searches recursively for `*.sigmf-meta`, so any parent folder works as long as `dataset.path` in the
config points at it. Filenames must follow `WiFi_air_X310_<DEVICE_ID>_<DISTANCE>_run<RUN>`; the device ID becomes the
class, and the distance and run are stored as metadata.

## Data type: the metadata is wrong, the converter compensates

The `.sigmf-meta` files declare `core:datatype = cf32` (complex float32, 8 bytes per sample), but the `.sigmf-data`
payloads are **complex128** (16 bytes per sample). Reading them as `complex64` yields twice the number of samples and
garbage values. `OracleConverter.read_sigmf_data` divides the file size by the annotated `core:sample_count` and
picks `complex64` (8 bytes) or `complex128` (16 bytes) accordingly. The I/Q channels are stored with the configured
`dataset.output_dtype` (`float64` in the ORACLE configs).

## Converting

Conversion runs automatically the first time you train with an ORACLE config. To convert without training:

```bash
# Uses dataset settings from the config (window length, class cap, window cap, split protocol, seed)
python oracle_dataset_runner.py --config configs/1dcnn.yaml --test-loader
# or, equivalently, through the training entry point
python -m src.training.train --config configs/1dcnn.yaml --prepare-only

# Check the result
python validate_oracle_dataset.py --dataset-dir datasets/oracle --report oracle_report.txt
```

Output (in `dataset.output_dir`, default `datasets/oracle/`):

| File | Content |
|---|---|
| `X.npy` | `(N, 2, window_length)`: I and Q channels for every window |
| `y.npy` | `(N,)`: integer class label per window |
| `device_mapping.json` | `{device_id: class_index}` |
| `dataset_info.json` | Shapes and the conversion settings used |
| `split_manifest.json` | One record per window: `device_id`, `source_file`, `run`, `distance`, `distance_ft`, `window_start/end`, `label`, `split`, `split_protocol` |

### Windowing

Each recording is cut into windows of `window_length` samples taken every `stride` samples (default
`stride = window_length // 2`, i.e. 50 % overlap). With `max_windows_per_recording` (alias `max_windows_per_source`)
set, windows are sub-sampled evenly across the recording, which keeps the whole capture represented while bounding
memory. Without a cap, the converter estimates the output size first and aborts if it exceeds `max_dataset_gib`.

### Splits

With `protocol: grouped_stratified_by_label_and_distance` (used by all ORACLE configs), whole recordings are assigned
to splits, never individual windows. For each transmitter and each distance that has two runs, one run goes to train
and the other to the evaluation pool (val/test). Every distance is therefore seen in training, and evaluation windows
always come from a *different recording* than the training windows. This is a held-out-recording split. It is
**not** a held-out-distance test (plan experiment E3), which still needs its own split.
