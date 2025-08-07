import argparse
import os
import subprocess
import sys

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

def export_to_onnx(checkpoint_path, onnx_path):
    """Exports a checkpoint to ONNX format."""
    print(f"--- Exporting {checkpoint_path} to {onnx_path} ---")

    export_command = [
        ".venv/bin/python3",
        "-m", "optispeech.onnx.export",
        checkpoint_path,
        onnx_path
    ]
    run_command(export_command)
    print("--- Export complete ---")

def run_inference(onnx_path, text, output_dir):
    """Runs inference with the exported ONNX model."""
    print(f"--- Running inference on '{text}' ---")

    inference_command = [
        "ospeech",
        onnx_path,
        f"\"{text}\"",
        output_dir,
        "--no-split"
    ]
    run_command(inference_command)
    print(f"--- Inference complete, output saved in {output_dir} ---")


def main():
    """Main function to parse arguments and run commands."""

    if not os.path.basename(os.getcwd()) == 'optispeech':
        print("Error: This script must be run from within the 'optispeech' directory.")
        sys.exit(1)

    parser = argparse.ArgumentParser(description="Export a model to ONNX and run inference.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- Export Command ---
    parser_export = subparsers.add_parser("export", help="Export a checkpoint to ONNX.")
    parser_export.add_argument("checkpoint_path", type=str, help="Path to the model checkpoint.")
    parser_export.add_argument("onnx_path", type=str, help="Path to save the ONNX model.")
    parser_export.set_defaults(func=lambda args: export_to_onnx(args.checkpoint_path, args.onnx_path))

    # --- Inference Command ---
    parser_inference = subparsers.add_parser("infer", help="Run inference with an ONNX model.")
    parser_inference.add_argument("onnx_path", type=str, help="Path to the ONNX model.")
    parser_inference.add_argument("text", type=str, help="Text to synthesize.")
    parser_inference.add_argument("--output_dir", type=str, default=".", help="Directory to save the output audio.")
    parser_inference.set_defaults(func=lambda args: run_inference(args.onnx_path, args.text, args.output_dir))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
