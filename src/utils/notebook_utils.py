"""
Helpers for running this project from Jupyter notebooks on remote GPU machines.

The notebooks in ``notebooks/`` are thin, readable wrappers around the same
command-line entry points used locally (``src.training.train`` and
``src.evaluation.robustness_suite``). This module holds the plumbing those
notebooks share, so every notebook cell stays short:

* platform detection (Google Colab, Kaggle, or any other Jupyter server),
* dependency installation that does not clobber a preinstalled CUDA PyTorch,
* GPU reporting,
* staging data (download / extract a converted dataset archive),
* generating per-machine copies of the YAML configs,
* running a training / robustness module as a subprocess with live output,
* collecting metrics, parameter counts, latency, and robustness tables,
* packaging results for download.

Only the standard library is imported at module level. Heavy dependencies
(torch, numpy, pandas, matplotlib, yaml) are imported inside the functions
that need them, so this file can be imported *before* requirements are
installed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

# Files that make a directory a "converted dataset" (the output of a converter).
CONVERTED_DATASET_FILES = ("X.npy", "y.npy", "device_mapping.json", "dataset_info.json")

# requirements.txt name -> importable module name, used to skip packages that
# are already installed (e.g. the CUDA build of torch that Colab/Kaggle ship).
_IMPORT_NAMES = {
    "scikit-learn": "sklearn",
    "pyyaml": "yaml",
    "jupyterlab": "jupyterlab",
}

# Packages needed to *host* notebooks on a workstation, but never inside a notebook kernel.
_SKIP_IN_KERNEL = {"jupyterlab"}


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def detect_platform() -> str:
    """Return 'colab', 'kaggle', or 'jupyter' (any other Jupyter server / local)."""
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    return "jupyter"


def find_repo_root(start: Optional[Path] = None) -> Optional[Path]:
    """Walk upwards from ``start`` until a directory containing src/training/train.py is found."""
    start = Path(start or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "src" / "training" / "train.py").exists():
            return candidate
    return None


def install_requirements(repo_root: Path, quiet: bool = True, force: bool = False) -> List[str]:
    """Install packages from requirements.txt that are not importable yet.

    Hosted notebooks already ship a CUDA-enabled PyTorch. Re-installing torch
    from PyPI there can replace it with a different CUDA build, so packages
    that already import are skipped unless ``force=True``. ``jupyterlab`` is
    skipped too: a running kernel does not need the notebook server.

    Returns the list of packages that were installed.
    """
    req_file = Path(repo_root) / "requirements.txt"
    wanted = []
    for line in req_file.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name = line.split("==")[0].split(">=")[0].split("<")[0].strip()
        if name.lower() in _SKIP_IN_KERNEL:
            continue
        import_name = _IMPORT_NAMES.get(name.lower(), name.lower().replace("-", "_"))
        if force or importlib.util.find_spec(import_name) is None:
            wanted.append(line)

    if wanted:
        cmd = [sys.executable, "-m", "pip", "install", *wanted]
        if quiet:
            cmd.insert(4, "-q")
        print("Installing:", " ".join(wanted))
        subprocess.run(cmd, check=True)
    else:
        print("All requirements already importable; nothing to install.")
    return wanted


def gpu_report(verbose: bool = True) -> Dict[str, Any]:
    """Describe the accelerator(s) visible to PyTorch."""
    import torch

    report: Dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "devices": [],
    }
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            report["devices"].append({
                "index": idx,
                "name": props.name,
                "memory_gib": round(props.total_memory / 1024 ** 3, 2),
                "compute_capability": f"{props.major}.{props.minor}",
            })

    if verbose:
        print(f"Python {report['python']} | PyTorch {report['torch']} | CUDA {report['cuda_version']}")
        if report["devices"]:
            for dev in report["devices"]:
                print(f"  GPU {dev['index']}: {dev['name']} ({dev['memory_gib']} GiB, sm_{dev['compute_capability']})")
        else:
            print("  No CUDA GPU visible. Training will fall back to CPU (slow).")
            print("  Colab: Runtime > Change runtime type > GPU.  Kaggle: Settings > Accelerator > GPU.")
    return report


def mount_google_drive(mount_point: str = "/content/drive") -> Optional[Path]:
    """Mount Google Drive on Colab. Returns the MyDrive path, or None elsewhere."""
    if detect_platform() != "colab":
        print("Not running on Colab; skipping Google Drive mount.")
        return None
    from google.colab import drive  # type: ignore

    drive.mount(mount_point)
    return Path(mount_point) / "MyDrive"


# ---------------------------------------------------------------------------
# Data staging
# ---------------------------------------------------------------------------

def is_converted_dataset(path: Path) -> bool:
    path = Path(path)
    return path.is_dir() and all((path / name).exists() for name in CONVERTED_DATASET_FILES)


def fetch(source: str | Path, dest_dir: Path) -> Path:
    """Return a local path for ``source``.

    ``source`` can be an http(s) URL (downloaded into ``dest_dir``) or a local
    path (returned unchanged, e.g. a file on a mounted Google Drive).
    """
    source_str = str(source)
    if source_str.startswith(("http://", "https://")):
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        filename = source_str.split("?", 1)[0].rstrip("/").split("/")[-1] or "download.bin"
        target = dest_dir / filename
        if target.exists():
            print(f"Already downloaded: {target}")
            return target
        print(f"Downloading {source_str} -> {target}")
        start = time.time()
        urllib.request.urlretrieve(source_str, target)
        print(f"  done in {time.time() - start:.0f}s ({target.stat().st_size / 1024 ** 2:.1f} MiB)")
        return target

    path = Path(source_str).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Data source not found: {path}")
    return path


def extract_converted_archive(archive: Path, datasets_dir: Path) -> Path:
    """Extract a .tar.gz/.tgz/.tar/.zip containing one converted dataset folder.

    The archive is expected to contain a single top-level folder such as
    ``wisig/`` holding X.npy, y.npy, device_mapping.json, dataset_info.json and
    split_manifest.json (this is what ``tar -czf wisig.tar.gz -C datasets wisig``
    produces). Returns the path of the extracted dataset folder.
    """
    archive = Path(archive)
    datasets_dir = Path(datasets_dir)
    datasets_dir.mkdir(parents=True, exist_ok=True)

    if archive.is_dir():
        if is_converted_dataset(archive):
            return archive
        raise ValueError(f"{archive} is a directory but not a converted dataset")

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            zf.extractall(datasets_dir)
    else:
        with tarfile.open(archive) as tf:
            names = tf.getnames()
            # filter="data" blocks absolute paths and path traversal (Python >= 3.12).
            if sys.version_info >= (3, 12):
                tf.extractall(datasets_dir, filter="data")
            else:
                tf.extractall(datasets_dir)

    top_levels = sorted({Path(n).parts[0] for n in names if n and not n.startswith("__MACOSX")})
    for name in top_levels:
        candidate = datasets_dir / name
        if is_converted_dataset(candidate):
            print(f"Extracted converted dataset -> {candidate}")
            return candidate
    if is_converted_dataset(datasets_dir):
        return datasets_dir
    raise ValueError(
        f"No converted dataset (X.npy, y.npy, device_mapping.json, dataset_info.json) found in {archive}"
    )


def _link_or_copy(source: Path, target: Path) -> None:
    """Expose ``source`` at ``target`` via a symlink (falls back to copying)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        print(f"Already present: {target}")
        return
    try:
        target.symlink_to(Path(source).resolve(), target_is_directory=Path(source).is_dir())
        print(f"Linked {target} -> {source}")
    except OSError:
        if Path(source).is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)
        print(f"Copied {source} -> {target}")


def stage_data(mode: str, source: str | Path | None, repo_root: Path) -> Optional[Path]:
    """Put a dataset where the configs expect it. Safe to call repeatedly.

    Modes
    -----
    ``"converted"``  ``source`` is a URL/path to a .tar.gz/.zip (or folder) of an
                     already-converted dataset. It is extracted into ``datasets/``
                     and the extracted folder is returned. Recommended for
                     hosted GPUs: archives are 0.2-0.8 GB instead of 4-58 GB raw.
    ``"wisig_pickle"`` ``source`` is a URL/path to a WiSig ``.pkl`` (e.g. ManySig.pkl).
                     It is linked to ``src/datasets/WiSig/<name>.pkl`` so the
                     stock WiSig configs find it; conversion happens at training.
    ``"oracle_raw"`` ``source`` is a directory on this machine holding ORACLE
                     dataset1 (the folder that contains ``KRI-16Devices-RawData``).
                     It is linked to ``src/datasets/ORACLE/dataset1/neu_m044q5210``.
    ``"local"``      Data is already inside the repo; nothing to do.
    """
    repo_root = Path(repo_root)
    mode = mode.lower()
    if mode == "local":
        print("DATA_MODE='local': using data already inside the repository.")
        return None
    if source in (None, ""):
        raise ValueError(f"DATA_MODE='{mode}' needs a source path or URL")

    if mode == "converted":
        marker = repo_root / "datasets" / ".staged_sources.json"
        staged = json.loads(marker.read_text()) if marker.exists() else {}
        previous = staged.get(str(source))
        if previous and is_converted_dataset(Path(previous)):
            print(f"Converted dataset already staged: {previous}")
            return Path(previous)
        local = fetch(source, repo_root / "downloads")
        dataset_dir = extract_converted_archive(local, repo_root / "datasets")
        staged[str(source)] = str(dataset_dir)
        marker.write_text(json.dumps(staged, indent=2))
        return dataset_dir

    if mode == "wisig_pickle":
        local = fetch(source, repo_root / "downloads")
        _link_or_copy(local, repo_root / "src" / "datasets" / "WiSig" / local.name)
        return None

    if mode == "oracle_raw":
        local = Path(str(source)).expanduser()
        if not (local / "KRI-16Devices-RawData").exists():
            print(f"Warning: {local} does not contain KRI-16Devices-RawData/; check the path.")
        _link_or_copy(local, repo_root / "src" / "datasets" / "ORACLE" / "dataset1" / "neu_m044q5210")
        return None

    raise ValueError("DATA_MODE must be one of: converted, wisig_pickle, oracle_raw, local")


def check_split_leakage(manifest: Sequence[Dict[str, Any]]) -> List[str]:
    """Return source recordings whose windows appear in more than one split.

    An empty list means the grouped split held: no recording leaks between
    train and evaluation.
    """
    splits_per_source: Dict[str, set] = {}
    for entry in manifest:
        splits_per_source.setdefault(str(entry.get("source_file")), set()).add(entry.get("split"))
    return sorted(src for src, splits in splits_per_source.items() if len(splits) > 1)


def dataset_overview(dataset_dir: Path):
    """Load a converted dataset and return (info dict, per-split class-count DataFrame, manifest)."""
    import numpy as np
    import pandas as pd

    dataset_dir = Path(dataset_dir)
    y = np.load(dataset_dir / "y.npy")
    info = json.loads((dataset_dir / "dataset_info.json").read_text())
    mapping = json.loads((dataset_dir / "device_mapping.json").read_text())
    manifest_path = dataset_dir / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []

    id_to_device = {v: k for k, v in mapping.items()}
    if manifest and len(manifest) == len(y):
        splits = [entry.get("split", "?") for entry in manifest]
    else:
        splits = ["(no manifest)"] * len(y)
    frame = pd.DataFrame({"label": y, "split": splits})
    frame["device"] = frame["label"].map(id_to_device)
    counts = frame.pivot_table(index=["label", "device"], columns="split", aggfunc="size", fill_value=0)
    return info, counts, manifest


# ---------------------------------------------------------------------------
# Configs and runs
# ---------------------------------------------------------------------------

def deep_merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def make_run_config(
    base_config: str | Path,
    repo_root: Path,
    converted_dataset_dir: Optional[Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
    name: Optional[str] = None,
) -> Path:
    """Write a machine-specific copy of a config to configs/generated/ and return its path.

    * ``converted_dataset_dir``: point ``dataset.path`` *and* ``dataset.output_dir``
      at an already-converted dataset, so ``train.py`` skips conversion and the
      split manifest is reused exactly as it was created.
    * ``overrides``: nested dict merged into the config, e.g.
      ``{"training": {"epochs": 5}}``.
    * ``name``: file name stem for the generated config (default: base stem).

    The original config in configs/ is never modified.
    """
    import yaml

    repo_root = Path(repo_root)
    base_path = Path(base_config)
    if not base_path.is_absolute():
        base_path = repo_root / base_path
    config = yaml.safe_load(base_path.read_text())

    if converted_dataset_dir is not None:
        converted = Path(converted_dataset_dir).resolve()
        if not is_converted_dataset(converted):
            raise ValueError(f"{converted} is not a converted dataset directory")
        info = json.loads((converted / "dataset_info.json").read_text())
        config["dataset"]["path"] = str(converted)
        config["dataset"]["output_dir"] = str(converted)
        window = info.get("window_size")
        if window is not None and int(config["dataset"].get("window_length", window)) != int(window):
            print(
                f"Note: converted data has window_size={window}; overriding "
                f"dataset.window_length={config['dataset'].get('window_length')}."
            )
            config["dataset"]["window_length"] = int(window)
            if "window_size" in config.get("model", {}):
                config["model"]["window_size"] = int(window)

    config = deep_merge(config, overrides or {})

    out_dir = repo_root / "configs" / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name or base_path.stem}.yaml"
    out_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return out_path


def run_module(module: str, args: Sequence[str], repo_root: Path, gpu_index: Optional[int] = None) -> None:
    """Run ``python -m <module> <args>`` from the repo root, streaming its output live.

    ``gpu_index`` pins the run to one GPU on multi-GPU servers by setting
    CUDA_VISIBLE_DEVICES for the child process only.
    """
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)

    cmd = [sys.executable, "-m", module, *map(str, args)]
    print("$", " ".join(cmd))
    start = time.time()
    with subprocess.Popen(
        cmd, cwd=str(repo_root), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        returncode = proc.wait()
    print(f"[exit code {returncode} after {time.time() - start:.0f}s]")
    if returncode != 0:
        raise RuntimeError(f"{module} failed with exit code {returncode}")


def config_output_dir(config_path: Path, repo_root: Path) -> Path:
    """Return the resolved training.output_dir of a config."""
    import yaml

    config = yaml.safe_load(Path(config_path).read_text())
    out = Path(config["training"].get("output_dir", "results/run"))
    return out if out.is_absolute() else Path(repo_root) / out


def save_environment(run_dir: Path, repo_root: Path) -> Path:
    """Record platform, GPU, git commit and `pip freeze` in <run_dir>/environment.json."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, timeout=10
        ).stdout.strip() or "unknown"
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_root, capture_output=True, text=True, timeout=10
        ).stdout.strip())
    except Exception:
        commit, dirty = "unknown", None
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
    ).stdout.splitlines()
    env = {
        "platform": detect_platform(),
        "hostname": platform.node(),
        "os": platform.platform(),
        "git_commit": commit,
        "git_dirty": dirty,
        "gpu": gpu_report(verbose=False),
        "pip_freeze": freeze,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out = run_dir / "environment.json"
    out.write_text(json.dumps(env, indent=2))
    return out


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def load_run(run_dir: Path) -> Dict[str, Any]:
    """Load metrics.json and config.yaml from a run directory."""
    import yaml

    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    return {"run_dir": run_dir, "metrics": metrics, "config": config}


def parameter_count_and_latency(
    run_dir: Path,
    batch_size: int = 1,
    repeats: int = 50,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Rebuild the run's model, count its parameters and time a forward pass.

    Latency is the median wall-clock time of ``repeats`` forward passes on a
    random input of the model's input shape, after a short warm-up. On GPU the
    device is synchronised around every pass so the timing is real.
    """
    import torch

    from src.training.train import build_model

    run = load_run(run_dir)
    config, metrics = run["config"], run["metrics"]
    dataset_meta = metrics.get("dataset", {})
    num_classes = int(dataset_meta.get("num_classes", config["model"].get("classes", 2)))
    channels, window = (int(v) for v in dataset_meta.get("input_shape", [2, config["dataset"]["window_length"]]))

    model, name = build_model(config["model"], num_classes, input_channels=channels, window_size=window)
    checkpoint = Path(run_dir) / f"{name}.pt"
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.to(dev).eval()

    params = sum(p.numel() for p in model.parameters())
    x = torch.randn(batch_size, channels, window, device=dev)
    timings = []
    with torch.no_grad():
        for i in range(repeats + 5):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            if i >= 5:  # skip warm-up iterations
                timings.append((time.perf_counter() - start) * 1000.0)
    timings.sort()
    return {
        "parameters": int(params),
        "latency_ms_median": round(timings[len(timings) // 2], 4),
        "latency_batch_size": batch_size,
        "latency_device": str(dev),
    }


def summarize_runs(run_dirs: Iterable[Path], with_latency: bool = True):
    """Build a comparison table (pandas DataFrame) across run directories."""
    import pandas as pd

    rows = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        if not (run_dir / "metrics.json").exists():
            print(f"Skipping {run_dir}: no metrics.json")
            continue
        run = load_run(run_dir)
        m, cfg = run["metrics"], run["config"]
        row = {
            "run": run_dir.name,
            "dataset": cfg["dataset"].get("name"),
            "model": m.get("training", {}).get("model_name", cfg["model"].get("name")),
            "input_shape": tuple(m.get("dataset", {}).get("input_shape", [])),
            "classes": m.get("dataset", {}).get("num_classes"),
            "split": (cfg["dataset"].get("split") or {}).get("protocol") if isinstance(cfg["dataset"].get("split"), dict) else cfg["dataset"].get("split"),
            "train_acc": m.get("metadata", {}).get("training_accuracy"),
            "test_acc": m.get("accuracy"),
            "macro_f1": m.get("macro_f1"),
            # Test split alone: the honest number when training used the validation
            # split (the neuroevolution overfitting penalty does).
            "test_only_acc": (m.get("partitions") or {}).get("test", {}).get("accuracy"),
            "test_only_macro_f1": (m.get("partitions") or {}).get("test", {}).get("macro_f1"),
            "seed": m.get("metadata", {}).get("random_seed"),
            "git_commit": str(m.get("metadata", {}).get("git_commit", ""))[:7],
            "trained_on": m.get("metadata", {}).get("device"),
        }
        if with_latency:
            try:
                row.update(parameter_count_and_latency(run_dir))
            except Exception as exc:  # keep the table even if a model cannot be rebuilt
                row["parameters"] = None
                row["latency_ms_median"] = None
                print(f"Could not benchmark {run_dir.name}: {exc}")
        rows.append(row)
    return pd.DataFrame(rows)


_IMPAIRMENT_SECTIONS = ("snr_sweep", "carrier_frequency_offset", "phase_rotation", "timing_offset", "fading_multipath")


def robustness_tables(report: Dict[str, Any]) -> Dict[str, Any]:
    """Turn a robustness_report.json dict into one DataFrame per test family."""
    import pandas as pd

    tables = {section: pd.DataFrame(report.get(section, [])) for section in _IMPAIRMENT_SECTIONS}
    adv = report.get("adversarial", {})
    tables["adversarial"] = pd.DataFrame([{"attack": k, **v} for k, v in adv.items()])
    cross = []
    for key in ("cross_receiver_split", "cross_day_split"):
        entry = report.get(key, {}) or {}
        cross.append({
            "test": key,
            "status": entry.get("status"),
            "accuracy": entry.get("accuracy"),
            "macro_f1": entry.get("macro_f1"),
            "detail": entry.get("reason") or entry.get("holdout_receivers") or entry.get("test_days"),
        })
    tables["cross_domain"] = pd.DataFrame(cross)
    return tables


def worst_case_accuracy(report: Dict[str, Any]) -> Dict[str, Any]:
    """Minimum accuracy over all synthetic impairment scenarios (excluding adversarial)."""
    worst = {"accuracy": float("inf"), "section": None, "scenario": None}
    for section in _IMPAIRMENT_SECTIONS:
        for row in report.get(section, []):
            if row["accuracy"] < worst["accuracy"]:
                label = row.get("scenario") or f"normalized_offset={row.get('normalized_offset')}"
                worst = {"accuracy": float(row["accuracy"]), "section": section, "scenario": label}
    return worst


def plot_robustness(report: Dict[str, Any], title: str = ""):
    """Plot accuracy and macro-F1 versus each swept impairment. Returns the figure."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    axes = axes.ravel()
    baseline = report.get("baseline", {}).get("accuracy")

    def _line(ax, rows, x_key, x_label, transform=None):
        if not rows:
            ax.set_visible(False)
            return
        xs = [transform(r) if transform else r[x_key] for r in rows]
        ax.plot(xs, [r["accuracy"] for r in rows], marker="o", label="accuracy")
        ax.plot(xs, [r["macro_f1"] for r in rows], marker="s", linestyle="--", label="macro-F1")
        if baseline is not None:
            ax.axhline(baseline, color="grey", linewidth=1, linestyle=":", label="clean baseline")
        ax.set_xlabel(x_label)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)

    snr_rows = report.get("snr_sweep", [])
    _line(axes[0], snr_rows, "scenario", "SNR (dB); 40 = clean",
          transform=lambda r: 40.0 if r["scenario"] == "clean" else float(r["scenario"].split("_")[1].rstrip("db")))
    axes[0].set_title("AWGN SNR sweep")
    axes[0].invert_xaxis()

    _line(axes[1], report.get("carrier_frequency_offset", []), "normalized_offset", "normalized CFO (cycles/sample)")
    axes[1].set_title("Carrier-frequency offset")

    static = [r for r in report.get("phase_rotation", []) if "phase_degrees" in r]
    _line(axes[2], static, "phase_degrees", "static phase offset (deg)")
    axes[2].set_title("Phase rotation")

    shifts = [r for r in report.get("timing_offset", []) if "shift_samples" in r]
    _line(axes[3], shifts, "shift_samples", "integer shift (samples)")
    axes[3].set_title("Timing offset")

    bars = [r for r in report.get("fading_multipath", [])]
    bars += [r for r in report.get("phase_rotation", []) if "phase_degrees" not in r]
    bars += [r for r in report.get("timing_offset", []) if "fractional_delay" in r]
    if bars:
        axes[4].barh([r["scenario"] for r in bars], [r["accuracy"] for r in bars])
        axes[4].set_xlim(0, 1)
        axes[4].set_title("Fading / random phase / fractional delay (accuracy)")
    else:
        axes[4].set_visible(False)

    adv = report.get("adversarial", {})
    if adv:
        names = ["clean"] + [f"{k.upper()}\neps={v.get('epsilon')}" for k, v in adv.items()]
        values = [baseline or 0.0] + [v["accuracy"] for v in adv.values()]
        axes[5].bar(names, values)
        axes[5].set_ylim(0, 1)
        axes[5].set_title("Adversarial (white-box) accuracy")
    else:
        axes[5].set_visible(False)

    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(title or report.get("results_dir", ""))
    fig.tight_layout()
    return fig


def archive_paths(paths: Iterable[Path], out_file: Path, root: Optional[Path] = None) -> Path:
    """Pack files/folders into a .tar.gz (paths stored relative to ``root``)."""
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_file, "w:gz") as tf:
        for path in paths:
            path = Path(path)
            if not path.exists():
                print(f"Skipping missing path: {path}")
                continue
            arcname = path.relative_to(root) if root is not None else path.name
            tf.add(path, arcname=str(arcname))
    print(f"Wrote {out_file} ({out_file.stat().st_size / 1024 ** 2:.1f} MiB)")
    return out_file


def deliver(path: Path, persist_dir: Optional[Path] = None) -> None:
    """Make a results archive retrievable from a remote machine.

    * copies it into ``persist_dir`` if given (e.g. a mounted Google Drive folder),
    * on Colab, also triggers a browser download,
    * otherwise prints where the file is (Kaggle: Output tab; JupyterLab: file browser / scp).
    """
    path = Path(path)
    if persist_dir is not None:
        persist_dir = Path(persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, persist_dir / path.name)
        print(f"Copied to {persist_dir / path.name}")
    where = detect_platform()
    if where == "colab":
        from google.colab import files  # type: ignore

        files.download(str(path))
    elif where == "kaggle":
        print(f"Saved under /kaggle/working; it will appear in the notebook's Output tab: {path}")
    else:
        print(f"Archive ready: {path}")
        print(f"From your own machine: scp <user>@<server>:{path.resolve()} .")
