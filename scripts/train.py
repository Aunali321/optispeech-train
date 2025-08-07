import argparse
import os
import subprocess
import sys
import fileinput
from pathlib import Path

def run_command(command, check=True):
    """Runs a command in a subprocess and streams its output."""
    print(f"Executing: {' '.join(command)}")
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )
    for line in process.stdout:
        print(line, end="")
    process.wait()
    if check and process.returncode != 0:
        print(f"Error: Command '{' '.join(command)}' failed with exit code {process.returncode}")
        sys.exit(process.returncode)

def download_and_setup_data(release_tag):
    """Downloads and sets up the dataset and pretrained models."""
    print(f"--- Downloading and setting up data from release: {release_tag} ---")

    repo_url = "https://github.com/Aunali321/optispeech-train"

    # Download files from GitHub release
    run_command(["gh", "release", "download", release_tag, "-R", repo_url, "--pattern", "last.ckpt.7z"])
    run_command(["gh", "release", "download", release_tag, "-R", repo_url, "--pattern", "guj_dataset.7z"])
    run_command(["gh", "release", "download", release_tag, "-R", repo_url, "--pattern", "guj.yaml"])
    run_command(["gh", "release", "download", release_tag, "-R", repo_url, "--pattern", "gujju.yaml"])

    # Extract archives
    run_command(["7z", "x", "last.ckpt.7z"])
    run_command(["7z", "x", "guj_dataset.7z"])

    # Organize files
    os.makedirs("data", exist_ok=True)
    if os.path.exists("guj_dataset"):
        run_command(["mv", "guj_dataset", "data/"])
    if os.path.exists("guj.yaml"):
        os.makedirs("configs/data", exist_ok=True)
        run_command(["mv", "guj.yaml", "configs/data/guj.yaml"])
    if os.path.exists("gujju.yaml"):
        os.makedirs("configs/experiment", exist_ok=True)
        run_command(["mv", "gujju.yaml", "configs/experiment/gujju.yaml"])

    print("--- Data setup complete ---")


def fix_file_paths(train_file, val_file):
    """Replaces a placeholder path in the given files with the current working directory."""
    print(f"--- Fixing paths in {train_file} and {val_file} ---")

    placeholder = "/root/israwave/lab/optispeech/"
    replacement = os.getcwd() + "/"

    for line in fileinput.input([train_file, val_file], inplace=True):
        print(line.replace(placeholder, replacement), end='')

    print("--- Path fixing complete ---")


def train(args):
    """Constructs and runs the training command."""
    print("--- Starting Training ---")

    train_command = [
        ".venv/bin/python",
        "-m", "optispeech.train",
        f"experiment={args.experiment}",
        f"model.train_args.evaluate_utmos={args.evaluate_utmos}",
        f"data.batch_size={args.batch_size}",
        f"data.num_workers={args.num_workers}",
        f"data.train_filelist_path={args.train_filelist_path}",
        f"data.valid_filelist_path={args.valid_filelist_path}",
        f"paths.log_dir={args.log_dir}",
        f"callbacks.model_checkpoint.every_n_epochs={args.every_n_epochs}",
        f"callbacks.model_checkpoint.save_last={args.save_last}",
        f"callbacks.model_checkpoint.save_on_train_epoch_end={args.save_on_train_epoch_end}",
        f"trainer.check_val_every_n_epoch={args.check_val_every_n_epoch}",
    ]

    if args.mode == "multi-gpu":
        train_command.extend([
            "trainer=ddp",
            "trainer.devices=[0]",  # Or make this configurable
            "trainer.strategy=ddp_find_unused_parameters_true",
            "trainer.accelerator=gpu",
            "trainer.sync_batchnorm=True",
        ])

    if args.resume_from_checkpoint:
        train_command.append(f"ckpt_path={args.resume_from_checkpoint}")

    run_command(train_command)
    print("--- Training complete ---")


def upload_checkpoint(checkpoint_path, release_tag):
    """Uploads a checkpoint to a GitHub release."""
    print(f"--- Uploading checkpoint: {checkpoint_path} to release: {release_tag} ---")

    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint file not found at {checkpoint_path}")
        sys.exit(1)

    archive_name = f"{os.path.basename(checkpoint_path)}.7z"
    repo_url = "https://github.com/Aunali321/optispeech-train"

    # Create archive
    run_command(["7z", "a", archive_name, checkpoint_path])

    # Upload to release
    run_command(["gh", "release", "upload", release_tag, archive_name, "-R", repo_url, "--clobber"])

    # Clean up
    os.remove(archive_name)

    print("--- Upload complete ---")

def find_checkpoints(log_dir):
    """Finds all checkpoint files in the log directory."""
    print(f"--- Searching for checkpoints in {log_dir} ---")
    p = Path(log_dir)
    checkpoints = list(p.rglob("*.ckpt"))
    if not checkpoints:
        print("No checkpoints found.")
        return

    print("Found checkpoints:")
    for ckpt in checkpoints:
        print(ckpt)


def main():
    """Main function to parse arguments and run commands."""

    # Check if running from optispeech directory
    if not os.path.basename(os.getcwd()) == 'optispeech':
        print("Error: This script must be run from within the 'optispeech' directory.")
        sys.exit(1)

    parser = argparse.ArgumentParser(description="A script to train the OptiSpeech model.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- Download Command ---
    parser_download = subparsers.add_parser("download", help="Download and set up data from a GitHub release.")
    parser_download.add_argument("--release-tag", type=str, default="v0.1.0", help="The GitHub release tag to download from.")
    parser_download.set_defaults(func=lambda args: download_and_setup_data(args.release_tag))

    # --- Fix Paths Command ---
    parser_fix_paths = subparsers.add_parser("fix_paths", help="Fix file paths in data files.")
    parser_fix_paths.add_argument("--train-file", type=str, default="data/guj_dataset/train.txt")
    parser_fix_paths.add_argument("--val-file", type=str, default="data/guj_dataset/val.txt")
    parser_fix_paths.set_defaults(func=lambda args: fix_file_paths(args.train_file, args.val_file))

    # --- Train Command ---
    parser_train = subparsers.add_parser("train", help="Run the training process.")
    parser_train.add_argument("--mode", choices=["single-gpu", "multi-gpu"], default="single-gpu")
    parser_train.add_argument("--resume_from_checkpoint", type=str, help="Path to checkpoint to resume from.")
    # Add all other training arguments from the notebook
    parser_train.add_argument("--experiment", type=str, default="gujju")
    parser_train.add_argument("--evaluate_utmos", type=bool, default=False)
    parser_train.add_argument("--batch_size", type=int, default=12)
    parser_train.add_argument("--num_workers", type=int, default=12)
    parser_train.add_argument("--train_filelist_path", type=str, default="data/guj_dataset/train.txt")
    parser_train.add_argument("--valid_filelist_path", type=str, default="data/guj_dataset/val.txt")
    parser_train.add_argument("--log_dir", type=str, default="data/guj_dataset/logs")
    parser_train.add_argument("--every_n_epochs", type=int, default=5)
    parser_train.add_argument("--save_last", type=bool, default=True)
    parser_train.add_argument("--save_on_train_epoch_end", type=bool, default=True)
    parser_train.add_argument("--check_val_every_n_epoch", type=int, default=25)
    parser_train.set_defaults(func=train)

    # --- Upload Command ---
    parser_upload = subparsers.add_parser("upload", help="Upload a checkpoint to GitHub releases.")
    parser_upload.add_argument("checkpoint_path", type=str, help="Path to the checkpoint file to upload.")
    parser_upload.add_argument("--release-tag", type=str, default="v0.1.0", help="The GitHub release tag to upload to.")
    parser_upload.set_defaults(func=lambda args: upload_checkpoint(args.checkpoint_path, args.release_tag))

    # --- Find Checkpoints Command ---
    parser_find = subparsers.add_parser("find_checkpoints", help="Find all checkpoints in the log directory.")
    parser_find.add_argument("--log_dir", type=str, default="data/guj_dataset/logs", help="The directory to search for checkpoints.")
    parser_find.set_defaults(func=lambda args: find_checkpoints(args.log_dir))

    # --- HuggingFace Login Info ---
    parser_hf_login = subparsers.add_parser("hf_login", help="Show instructions for HuggingFace login.")
    parser_hf_login.set_defaults(func=lambda args: print("Please run 'huggingface-cli login' and enter your token."))


    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
