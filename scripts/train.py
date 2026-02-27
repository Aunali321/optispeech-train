"""Train the optispeech Gujarati TTS model."""

import argparse
import os
import subprocess
import sys


def run(cmd, cwd=None):
    """Run a shell command, printing it first."""
    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train optispeech Gujarati TTS model")
    parser.add_argument(
        "--optispeech-dir",
        type=str,
        default="optispeech",
        help="Path to optispeech repository (default: optispeech)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=12,
        help="Batch size (default: 12)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=12,
        help="Number of data loader workers (default: 12)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--multi-gpu",
        action="store_true",
        help="Enable multi-GPU training with DDP",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default="[0]",
        help="GPU devices for multi-GPU training (default: [0])",
    )
    parser.add_argument(
        "--checkpoint-every-n-epochs",
        type=int,
        default=5,
        help="Save checkpoint every N epochs (default: 5)",
    )
    parser.add_argument(
        "--val-every-n-epoch",
        type=int,
        default=25,
        help="Run validation every N epochs (default: 25)",
    )
    parser.add_argument(
        "--download-release",
        action="store_true",
        help="Download dataset and checkpoint from GitHub release before training",
    )
    return parser.parse_args()


def download_release(optispeech_dir):
    """Download dataset and configs from GitHub release."""
    repo = "https://github.com/Aunali321/optispeech-train"
    artifacts = [
        ("last.ckpt.7z", None),
        ("guj_dataset.7z", None),
        ("guj.yaml", None),
        ("gujju.yaml", None),
    ]
    for pattern, _ in artifacts:
        run(f"gh release download v0.1.0 -R {repo} --pattern '{pattern}'")

    run("7z x last.ckpt.7z")
    run("7z x guj_dataset.7z")

    data_dir = os.path.join(optispeech_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    run(f"mv guj_dataset {data_dir}/")
    run(f"mv guj.yaml {optispeech_dir}/configs/data/guj.yaml")
    run(f"mv gujju.yaml {optispeech_dir}/configs/experiment/gujju.yaml")

    # Fix paths in train/val splits
    cwd = os.path.abspath(optispeech_dir)
    run(
        f'sed -i "s|/root/israwave/lab/optispeech/|{cwd}/|g" '
        f"{data_dir}/guj_dataset/val.txt {data_dir}/guj_dataset/train.txt"
    )


def main():
    args = parse_arguments()
    optispeech_dir = os.path.abspath(args.optispeech_dir)

    if args.download_release:
        download_release(optispeech_dir)

    cmd_parts = [
        sys.executable, "-m", "optispeech.train",
        'experiment="gujju"',
        "model.train_args.evaluate_utmos=false",
        f"data.batch_size={args.batch_size}",
        f"data.num_workers={args.num_workers}",
        'data.train_filelist_path="data/guj_dataset/train.txt"',
        'data.valid_filelist_path="data/guj_dataset/val.txt"',
        'paths.log_dir="data/guj_dataset/logs"',
        f"callbacks.model_checkpoint.every_n_epochs={args.checkpoint_every_n_epochs}",
        "callbacks.model_checkpoint.save_last=True",
        "callbacks.model_checkpoint.save_on_train_epoch_end=True",
        f"trainer.check_val_every_n_epoch={args.val_every_n_epoch}",
    ]

    if args.multi_gpu:
        cmd_parts.extend([
            "trainer=ddp",
            f"trainer.devices={args.devices}",
            "trainer.strategy=ddp_find_unused_parameters_true",
            "trainer.accelerator=gpu",
            "trainer.sync_batchnorm=True",
        ])

    if args.checkpoint:
        cmd_parts.append(f'ckpt_path="{args.checkpoint}"')

    cmd = " ".join(cmd_parts)
    run(cmd, cwd=optispeech_dir)


if __name__ == "__main__":
    main()
