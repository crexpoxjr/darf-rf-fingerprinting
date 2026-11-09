#!/usr/bin/env python3
"""
Convert (and optionally test-load) the ORACLE dataset1 SigMF recordings.

Settings are resolved in this order (first match wins):
    1. command-line flags
    2. the YAML config given with --config (default: configs/1dcnn.yaml)
    3. built-in defaults

Usage:
    python oracle_dataset_runner.py --config configs/1dcnn.yaml --test-loader
"""

import argparse
from pathlib import Path
import sys

# Add project root to path so `src.` imports work when run as a script.
sys.path.insert(0, str(Path(__file__).parent))

from src.datasets.oracle_converter import OracleConverter
from src.datasets.oracle_loader import load_oracle_dataset

DEFAULT_CONFIG = Path("configs") / "1dcnn.yaml"
DEFAULT_ORACLE_DIR = Path("src/datasets/ORACLE/dataset1/neu_m044q5210")
DEFAULT_OUTPUT_DIR = Path("datasets/oracle")


def _first(*values):
    """Return the first value that is not None."""
    for value in values:
        if value is not None:
            return value
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Convert ORACLE dataset1 SigMF recordings to training format"
    )
    parser.add_argument("--config", type=Path, default=None,
                        help=f"YAML config to read the dataset section from (default: {DEFAULT_CONFIG})")
    parser.add_argument("--oracle-dir", type=Path, default=None,
                        help="Raw ORACLE dataset1 root. Overrides dataset.path from the config")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory. Overrides dataset.output_dir (default: datasets/oracle)")
    parser.add_argument("--window-size", type=int, default=None,
                        help="Window size in samples (default: dataset.window_length or 256)")
    parser.add_argument("--stride", type=int, default=None,
                        help="Stride between windows (default: dataset.stride or window_size // 2)")
    parser.add_argument("--max-classes", type=int, default=None,
                        help="Cap on the number of devices/classes (default: dataset.max_classes or model.classes)")
    parser.add_argument("--max-windows-per-recording", type=int, default=None,
                        help="Cap on windows emitted per SigMF recording")
    parser.add_argument("--output-dtype", type=str, default=None,
                        help="Stored dtype for converted I/Q channels (default: dataset.output_dtype or float64)")
    parser.add_argument("--max-dataset-gib", type=float, default=None,
                        help="Abort if the estimated X size exceeds this and no window cap is set (default: 8.0)")
    parser.add_argument("--test-loader", action="store_true",
                        help="Test loading the dataset after conversion")

    args = parser.parse_args()

    project_root = Path(__file__).parent

    config_path = args.config or DEFAULT_CONFIG
    if not config_path.is_absolute():
        config_path = project_root / config_path

    config = {}
    if config_path.exists():
        import yaml

        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    elif args.config is not None:
        print(f"\n✗ ERROR: config not found: {config_path}")
        sys.exit(1)

    dataset_cfg = config.get("dataset", {})
    model_cfg = config.get("model", {})

    oracle_data = Path(_first(args.oracle_dir, dataset_cfg.get("path"), DEFAULT_ORACLE_DIR))
    if not oracle_data.is_absolute():
        oracle_data = project_root / oracle_data

    output_dir = Path(_first(args.output_dir, dataset_cfg.get("output_dir"), DEFAULT_OUTPUT_DIR))
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    effective_window_size = int(_first(args.window_size, dataset_cfg.get("window_length"), 256))
    effective_stride = int(_first(args.stride, dataset_cfg.get("stride"), max(1, effective_window_size // 2)))
    effective_max_classes = _first(args.max_classes, dataset_cfg.get("max_classes"), model_cfg.get("classes"))
    effective_max_windows = _first(
        args.max_windows_per_recording,
        dataset_cfg.get("max_windows_per_recording"),
        dataset_cfg.get("max_windows_per_source"),
    )
    effective_output_dtype = str(_first(args.output_dtype, dataset_cfg.get("output_dtype"), "float64"))
    effective_max_dataset_gib = float(_first(args.max_dataset_gib, dataset_cfg.get("max_dataset_gib"), 8.0))
    split_config = dataset_cfg.get("split")
    seed = int(dataset_cfg.get("seed", 42))

    print("=" * 70)
    print("ORACLE Dataset Conversion")
    print("=" * 70)

    # Verify source data exists
    if not oracle_data.exists():
        print(f"\n✗ ERROR: ORACLE data not found at {oracle_data}")
        print("\nPlease ensure the ORACLE dataset is located at:")
        print(f"  {oracle_data}")
        sys.exit(1)

    print(f"\nInput:  {oracle_data}")
    print(f"Output: {output_dir}")
    if config:
        print(f"Config: {config_path}")
    print(f"Window size: {effective_window_size} samples")
    print(f"Stride: {effective_stride} samples")
    if effective_max_classes is not None:
        effective_max_classes = int(effective_max_classes)
        print(f"Max classes: {effective_max_classes}")
    if effective_max_windows is not None:
        effective_max_windows = int(effective_max_windows)
        print(f"Max windows/recording: {effective_max_windows}")
    print(f"Output dtype: {effective_output_dtype}")

    # Convert dataset
    try:
        print("\n[1/3] Initializing converter...")
        converter = OracleConverter(
            oracle_dir=oracle_data,
            window_size=effective_window_size,
            stride=effective_stride,
            max_classes=effective_max_classes,
            max_windows_per_recording=effective_max_windows,
            output_dtype=effective_output_dtype,
            max_dataset_gib=effective_max_dataset_gib,
        )

        print("\n[2/3] Converting dataset...")
        X, y, device_mapping = converter.convert_dataset(split_config=split_config, seed=seed)

        print("\n[3/3] Saving converted data...")
        converter.save_dataset(X, y, device_mapping, output_dir, window_metadata=converter.window_metadata)

    except Exception as e:
        print(f"\n✗ Conversion failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Test loader if requested
    if args.test_loader:
        print("\n" + "=" * 70)
        print("Testing DataLoader")
        print("=" * 70)

        try:
            train_loader, test_loader, metadata = load_oracle_dataset(
                output_dir,
                split_ratio=0.8,
                batch_size=32
            )

            print("\n✓ DataLoader test successful!")
            print(f"\nDataset Info:")
            for key, value in metadata.items():
                if key != "device_mapping":
                    print(f"  {key}: {value}")

            print(f"\nDevice Mapping:")
            for device_id, class_idx in metadata["device_mapping"].items():
                print(f"  {device_id} -> class {class_idx}")

            # Show sample
            print("\n✓ Sample batch shapes:")
            batch = next(iter(train_loader))
            print(f"  x: {batch['x'].shape}")
            print(f"  y: {batch['y'].shape}")

        except Exception as e:
            print(f"\n✗ DataLoader test failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    print("\n" + "=" * 70)
    print("✓ Complete!")
    print("=" * 70)
    print("\nYou can now train a model with:")
    print(f"  python -m src.training.train --config {args.config or DEFAULT_CONFIG}")


if __name__ == "__main__":
    main()
