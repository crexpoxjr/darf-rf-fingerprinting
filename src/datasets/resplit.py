"""Re-assign the split of an already-converted dataset folder without re-reading the raw data.

The windows (X.npy, y.npy) are left untouched; only split_manifest.json changes. The new
folder links to the original arrays, so it costs no extra disk space.

Examples
--------
# WiSig: regroup so both equalization versions of a capture share one partition
python -m src.datasets.resplit --src datasets/wisig --dst datasets/wisig_g --dataset wisig

# Leakage ablation (R1): window-level random split of the same windows
python -m src.datasets.resplit --src datasets/wisig_g --dst datasets/wisig_window --dataset wisig \
    --protocol random_by_window
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ARRAY_FILES = ("X.npy", "y.npy")
COPY_FILES = ("device_mapping.json", "dataset_info.json")


def _converter_for(dataset: str):
    if dataset == "wisig":
        from src.datasets.wisig_converter import WiSigConverter as cls
    elif dataset == "oracle":
        from src.datasets.oracle_converter import OracleConverter as cls
    else:
        raise ValueError(f"unsupported dataset: {dataset}")
    # assign_window_splits uses no converter state, so skip __init__ (which would load raw data).
    return object.__new__(cls)


def resplit(src: Path, dst: Path, dataset: str, protocol: str, train: float, val: float, test: float, seed: int) -> dict:
    src, dst = Path(src).resolve(), Path(dst).resolve()
    manifest = json.loads((src / "split_manifest.json").read_text())
    converter = _converter_for(dataset)
    split_config = {"protocol": protocol, "train": train, "val": val, "test": test}
    manifest = converter.assign_window_splits(manifest, split_config=split_config, seed=seed)

    dst.mkdir(parents=True, exist_ok=True)
    for name in ARRAY_FILES:
        target = dst / name
        if target.exists() or target.is_symlink():
            target.unlink()
        os.symlink(src / name, target)
    for name in COPY_FILES:
        shutil.copy2(src / name, dst / name)
    (dst / "split_manifest.json").write_text(json.dumps(manifest))

    counts: dict = {}
    for record in manifest:
        counts[record["split"]] = counts.get(record["split"], 0) + 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--dataset", choices=["wisig", "oracle"], required=True)
    parser.add_argument("--protocol", default="grouped_stratified_by_label")
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = resplit(args.src, args.dst, args.dataset, args.protocol, args.train, args.val, args.test, args.seed)
    print(f"{args.dst}: {counts}")


if __name__ == "__main__":
    main()
