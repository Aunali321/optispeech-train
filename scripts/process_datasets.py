from datasets import load_dataset, Audio
import soundfile as sf
import pandas as pd
import os
import argparse

def parse_arguments():
    parser = argparse.ArgumentParser(description="Process a Hugging Face dataset for TTS training.")
    parser.add_argument('--dataset_name', type=str, required=True,
                       help='Name of the Hugging Face dataset (e.g., "Cossale/gujarati-interspeech").')
    parser.add_argument('--audio_column', type=str, default='audio',
                       help='Name of the column containing audio data.')
    parser.add_argument('--text_column', type=str, default='text',
                       help='Name of the column containing transcriptions.')
    parser.add_argument('--split', type=str, default='train',
                       help='Dataset split to process (e.g., "train").')
    parser.add_argument('--hours', type=float, default=None,
                       help='Number of hours of audio to process (optional).')
    parser.add_argument('--output_dir', type=str, default='train',
                       help='Directory to save the processed data.')
    parser.add_argument('--sample_rate', type=int, default=22050,
                       help='Target sample rate for the audio.')
    return parser.parse_args()

def main():
    args = parse_arguments()

    # Load the dataset
    print(f"Loading dataset: {args.dataset_name}, split: {args.split}")
    dataset = load_dataset(args.dataset_name, split=args.split)

    # Resample audio if necessary
    print(f"Resampling audio to {args.sample_rate} Hz")
    dataset = dataset.cast_column(args.audio_column, Audio(sampling_rate=args.sample_rate))

    # Create directory structure
    wav_dir = os.path.join(args.output_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)

    metadata = []
    total_duration = 0
    target_duration = args.hours * 3600 if args.hours else float('inf')

    print("Processing dataset...")
    for i, example in enumerate(dataset):
        if total_duration >= target_duration:
            print(f"Reached target duration of {args.hours} hours. Stopping.")
            break

        try:
            audio_data = example[args.audio_column]["array"]
            sampling_rate = example[args.audio_column]["sampling_rate"]
            text = example[args.text_column]

            duration = len(audio_data) / sampling_rate
            total_duration += duration

            # Create filename
            file_id = f"audio_{i:05d}.wav"
            filepath = os.path.join(wav_dir, file_id)

            # Save audio as WAV file
            sf.write(filepath, audio_data, sampling_rate)

            # Create metadata row (LJSpeech format)
            metadata.append({'file_id': file_id, 'text': text})

        except Exception as e:
            print(f"Skipping example {i} due to error: {e}")
            continue

    # Create metadata.csv
    df = pd.DataFrame(metadata)
    metadata_path = os.path.join(args.output_dir, "metadata.csv")
    df.to_csv(metadata_path, sep='|', index=False, header=False, encoding='utf-8')

    # Print statistics
    hours = total_duration // 3600
    minutes = (total_duration % 3600) // 60
    seconds = total_duration % 60

    print("\n--- Dataset Processing Complete ---")
    print(f"Total audio files processed: {len(metadata)}")
    print(f"Total duration: {int(hours)}:{int(minutes):02d}:{int(seconds):02d} (HH:MM:SS)")
    print(f"Processed data saved in: {args.output_dir}")

if __name__ == "__main__":
    main()