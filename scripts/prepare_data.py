import os
import subprocess
import sys
import argparse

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

def main():
    """Main function to run the data preparation process."""

    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(description="Prepare data for OptiSpeech training.")
    parser.add_argument("--train_data_path", type=str, default="/root/train", help="Path to the training data.")
    parser.add_argument("--dataset_path", type=str, default="/root/guj_dataset", help="Path to the dataset.")
    parser.add_argument("--val_split_percentage", type=int, default=10, help="Percentage of data to use for validation.")
    parser.add_argument("--model_name", type=str, default="guj", help="Name of the model.")
    parser.add_argument("--final_dataset_path", type=str, default="data/guj_dataset", help="Path to the final preprocessed dataset.")
    args = parser.parse_args()


    print("--- Starting Data Preparation ---")

    # Check if the script is run from the optispeech directory
    if not os.path.basename(os.getcwd()) == 'optispeech':
        print("Error: This script must be run from within the 'optispeech' directory.")
        sys.exit(1)

    # 1. Split dataset
    print("--- Splitting dataset ---")
    split_command = [
        "python3",
        "scripts/split_saspeech.py",
        args.train_data_path,
        args.dataset_path,
        str(args.val_split_percentage)
    ]
    run_command(split_command)

    # 2. Preprocess dataset
    print("--- Preprocessing dataset ---")
    preprocess_command = [
        "python3",
        "-m",
        "optispeech.tools.preprocess_dataset",
        args.model_name,
        args.dataset_path,
        args.final_dataset_path
    ]
    run_command(preprocess_command)

    # 3. Generate data statistics
    print("--- Generating data statistics ---")
    stats_command = [
        "python",
        "-m",
        "optispeech.tools.generate_data_statistics",
        args.model_name
    ]
    run_command(stats_command)

    print("--- Data Preparation Complete! ---")

if __name__ == "__main__":
    main()
