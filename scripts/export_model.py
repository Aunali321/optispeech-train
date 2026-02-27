"""Export trained optispeech checkpoint to ONNX and optionally test inference."""

import argparse
import subprocess
import sys


def run(cmd, cwd=None):
    """Run a shell command, printing it first."""
    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Export optispeech checkpoint to ONNX and test inference"
    )
    parser.add_argument(
        "checkpoint",
        type=str,
        help="Path to the .ckpt checkpoint file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="last.onnx",
        help="Output ONNX file path (default: last.onnx)",
    )
    parser.add_argument(
        "--optispeech-dir",
        type=str,
        default="optispeech",
        help="Path to optispeech repository (default: optispeech)",
    )
    parser.add_argument(
        "--test-text",
        type=str,
        default=None,
        help="Gujarati text to test inference with (optional)",
    )
    parser.add_argument(
        "--test-output-dir",
        type=str,
        default=".",
        help="Directory for test audio output (default: current directory)",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    # Export to ONNX
    run(
        f"{sys.executable} -m optispeech.onnx.export {args.checkpoint} {args.output}",
        cwd=args.optispeech_dir,
    )
    print(f"\nExported ONNX model to: {args.output}")

    # Optionally test inference
    if args.test_text:
        run(
            f'ospeech {args.output} "{args.test_text}" {args.test_output_dir} --no-split'
        )
        print(f"\nTest audio saved to: {args.test_output_dir}")


if __name__ == "__main__":
    main()
