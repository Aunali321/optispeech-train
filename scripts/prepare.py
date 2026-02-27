"""Prepare the dataset: clone optispeech, install deps, split data, generate stats."""

import argparse
import os
import subprocess
import sys


def run(cmd, cwd=None):
    """Run a shell command, printing it first."""
    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Prepare optispeech environment and dataset"
    )
    parser.add_argument(
        "--optispeech-dir",
        type=str,
        default="optispeech",
        help="Directory to clone optispeech into (default: optispeech)",
    )
    parser.add_argument(
        "--raw-data-dir",
        type=str,
        default="train",
        help="Directory containing raw processed data (default: train)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="guj_dataset",
        help="Output directory for split dataset (default: guj_dataset)",
    )
    parser.add_argument(
        "--val-percent",
        type=int,
        default=10,
        help="Percentage of data for validation split (default: 10)",
    )
    parser.add_argument(
        "--skip-clone",
        action="store_true",
        help="Skip cloning optispeech (if already cloned)",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip installing optispeech dependencies",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    optispeech_dir = os.path.abspath(args.optispeech_dir)

    # Step 1: Clone optispeech
    if not args.skip_clone:
        if os.path.exists(optispeech_dir):
            print(f"Directory {optispeech_dir} already exists, skipping clone.")
        else:
            run(f"git clone https://github.com/thewh1teagle/optispeech -b he-v1 {optispeech_dir}")

    # Step 2: Install optispeech and dependencies
    if not args.skip_install:
        run(f"uv pip install -e {optispeech_dir}")
        run("uv pip install torchaudio==2.3.1")

    # Step 3: Split dataset into train/val
    raw_data_dir = os.path.abspath(args.raw_data_dir)
    output_dir = os.path.abspath(args.output_dir)
    run(
        f"{sys.executable} scripts/split_saspeech.py {raw_data_dir} {output_dir} {args.val_percent}",
        cwd=optispeech_dir,
    )

    # Step 4: Preprocess dataset (generate train.txt, val.txt with features)
    data_output = os.path.join("data", "guj_dataset")
    run(
        f"{sys.executable} -m optispeech.tools.preprocess_dataset guj {output_dir} {data_output}",
        cwd=optispeech_dir,
    )

    # Step 5: Generate data statistics (updates guj.yaml)
    run(
        f"{sys.executable} -m optispeech.tools.generate_data_statistics guj",
        cwd=optispeech_dir,
    )

    print("\nPreparation complete! Dataset is ready for training.")


if __name__ == "__main__":
    main()
