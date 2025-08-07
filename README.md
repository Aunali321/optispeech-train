# Gujarati TTS Training

This repository contains code for training a Text-to-Speech (TTS) model for the Gujarati language using the [optispeech](httpshttps://github.com/thewh1teagle/optispeech) framework.

## Dataset

The model is trained on a 5-hour subset of the [Gujarati Interspeech Dataset](https://huggingface.co/datasets/Cossale/gujarati-interspeech) containing:
- 2817 audio files
- Total duration: 4:59:54 (HH:MM:SS)
- Single male speaker
- Decent quality recordings

Dataset structure:
```
train/
├── metadata.csv
└── wavs/
    └── 2817 wav files
```

## Project Structure

```
.
├── configs/                   # Configuration files
│   ├── data/guj.yaml          # Dataset statistics
│   └── experiment/gujju.yaml  # Training hyperparameters  
├── data/
│   └── guj_dataset/           # Preprocessed training data
│       ├── train.txt
│       ├── val.txt 
│       └── wavs/
└── scripts/
    ├── setup.py               # Environment setup script
    ├── prepare_data.py        # Dataset preparation script
    ├── train.py               # Training script
    ├── export.py              # Model export and testing
    └── process_dataset.py     # Data preprocessing
```

## Pre-trained Models

Pre-trained checkpoints and ONNX models are available in the [GitHub releases](https://github.com/Aunali321/optispeech-train/releases/tag/v0.1.0):
- `last.ckpt.7z`: Training checkpoint
- `last.onnx`: Exported ONNX model

## Workflow

The workflow is now based on Python scripts located in the `scripts/` directory.

### 1. Initial Setup

First, run the `setup.py` script to set up the environment. This will clone the `optispeech` repository and install all necessary system and Python dependencies using `uv`.

```bash
python3 scripts/setup.py
```
**Note:** This script requires `sudo` privileges for installing system packages and will prompt for a password. It only needs to be run once.

After setup, all subsequent scripts must be run from within the newly created `optispeech` directory.

```bash
cd optispeech
```

### 2. Process Raw Dataset

You can process any dataset from the Hugging Face Hub that contains audio and text columns. The `process_datasets.py` script will format it into the LJSpeech-like structure required by `optispeech`.

Example using the `facebook/voxpopuli` dataset (Estonian):
```bash
python3 ../scripts/process_datasets.py \
    --dataset_name "facebook/voxpopuli" \
    --audio_column "audio" \
    --text_column "normalized_text" \
    --split "train" \
    --hours 1 \
    --output_dir "data/voxpopuli_et"
```

Use the `--help` flag to see all available options:
```bash
python3 ../scripts/process_datasets.py --help
```

### 3. Prepare Data for Training

Next, prepare the processed dataset for training. This involves splitting the data, preprocessing it, and generating statistics.

```bash
python3 ../scripts/prepare_data.py
```
You can customize the paths and other parameters using command-line arguments. Run `python3 ../scripts/prepare_data.py --help` for more information.

### 4. Train the Model

You can either train a model from scratch or fine-tune from a pre-trained model. The `train.py` script provides several options for this.

First, if you want to use the pre-trained data and checkpoints from a GitHub release, download them. You can specify the release with the `--release-tag` argument.

```bash
python3 ../scripts/train.py download --release-tag v0.1.0
python3 ../scripts/train.py fix_paths
```

To start training (e.g., single GPU):
```bash
python3 ../scripts/train.py train --mode single-gpu
```
For more options, including multi-GPU training and resuming from a checkpoint, use `--help`:
```bash
python3 ../scripts/train.py train --help
```

### 5. Checkpointing

#### Finding Checkpoints
The training script will save checkpoints in the log directory (e.g., `data/guj_dataset/logs`). You can use the `find_checkpoints` command to easily locate them:
```bash
python3 ../scripts/train.py find_checkpoints --log_dir data/guj_dataset/logs
```

#### Uploading Checkpoints
You can upload a checkpoint to a GitHub release using the `upload` command.
```bash
python3 ../scripts/train.py upload <path_to_checkpoint.ckpt> --release-tag v0.1.0
```

### 6. Export and Run Inference

Once you have a trained checkpoint, you can export it to the ONNX format and run inference.

Export the model:
```bash
python3 ../scripts/export.py export <path_to_checkpoint.ckpt> model.onnx
```

Run inference:
```bash
python3 ../scripts/export.py infer model.onnx "કેમ છો?" --output_dir .
```

## Training Performance

- ~1 minute 30 seconds per epoch on NVIDIA RTX 4090
- Batch size: 14
- Workers: 12
- At 999 epochs (~402K steps) the model starts getting decent results (last.ckpt)

## Thanks ❤️
Special thanks to [gravityml](https://github.com/gravityml) for sponsoring compute resources.