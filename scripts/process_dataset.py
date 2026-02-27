"""Process the Gujarati Interspeech dataset into LJSpeech format."""

import argparse
import os

import pandas as pd
import soundfile as sf
from datasets import load_dataset


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Process Gujarati Interspeech dataset into LJSpeech format"
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=None,
        help="Number of hours to process (default: all data, max ~40 hours)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="train",
        help="Output directory for processed data (default: train)",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    dataset = load_dataset("Cossale/gujarati-interspeech", split="train")

    wav_dir = os.path.join(args.output_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)

    target_duration = args.hours * 3600 if args.hours else float("inf")

    # First pass: calculate cumulative durations to find cutoff index
    total_duration = 0
    process_until_idx = len(dataset)
    if args.hours:
        for idx, example in enumerate(dataset):
            audio_data = example["audio"]["array"]
            sampling_rate = example["audio"]["sampling_rate"]
            total_duration += len(audio_data) / sampling_rate
            if total_duration > target_duration:
                process_until_idx = idx
                break

    # Second pass: process and save audio files
    metadata = []
    total_duration = 0
    for i, example in enumerate(dataset):
        if i >= process_until_idx:
            break

        audio_data = example["audio"]["array"]
        sampling_rate = example["audio"]["sampling_rate"]
        total_duration += len(audio_data) / sampling_rate

        file_id = f"aud-{i:05d}-0001.wav"
        sf.write(os.path.join(wav_dir, file_id), audio_data, sampling_rate)

        metadata.append({"file_id": file_id[:-4], "text": example["text"]})

    # Save metadata.csv with pipe delimiter (LJSpeech format)
    df = pd.DataFrame(metadata)
    df.to_csv(
        os.path.join(args.output_dir, "metadata.csv"),
        sep="|",
        index=False,
        encoding="utf-8",
        header=False,
    )

    hours = total_duration // 3600
    minutes = (total_duration % 3600) // 60
    seconds = total_duration % 60

    print(f"\nDataset Statistics:")
    print(f"Total number of audio files: {len(metadata)}")
    print(f"Total duration: {hours:.0f}:{int(minutes):02d}:{int(seconds):02d} (HH:MM:SS)")
    print(f"\nCreated directory structure:")
    print(f"{args.output_dir}/")
    print(f"├── metadata.csv")
    print(f"└── wavs/")
    print(f"    └── {len(metadata)} wav files")


if __name__ == "__main__":
    main()
