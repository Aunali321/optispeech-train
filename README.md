# Gujarati TTS Training

Training pipeline for a Gujarati Text-to-Speech model using the [optispeech](https://github.com/thewh1teagle/optispeech) framework.

## Dataset

Trained on a 5-hour subset of the [Gujarati Interspeech Dataset](https://huggingface.co/datasets/Cossale/gujarati-interspeech):
- 2817 audio files
- Total duration: 4:59:54 (HH:MM:SS)
- Single male speaker

## Project Structure

```
.
├── configs/
│   ├── data/guj.yaml              # Dataset statistics
│   └── experiment/gujju.yaml      # Training hyperparameters
├── scripts/
│   ├── process_dataset.py         # Download & format dataset
│   ├── prepare.py                 # Clone optispeech, split data, generate stats
│   ├── train.py                   # Train the model
│   └── export_model.py            # Export checkpoint to ONNX
├── Dockerfile                     # Inference container
└── pyproject.toml                 # Project config (uv)
```

## Pre-trained Models

Pre-trained checkpoints and ONNX models are available in the [GitHub releases](https://github.com/Aunali321/optispeech-train/releases/tag/v0.1.0):
- `last.ckpt.7z`: Training checkpoint
- `last.onnx`: Exported ONNX model

## Setup

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install system dependencies
apt update && apt install -y espeak-ng clang cmake p7zip-full aria2 gh

# Install project
uv sync
```

## Usage

### 1. Process Dataset

Download and format the Gujarati Interspeech dataset into LJSpeech format:

```bash
uv run process-dataset --hours 5
```

### 2. Prepare for Training

Clone optispeech, install its dependencies, split data, and generate statistics:

```bash
uv run prepare
```

Options:
- `--skip-clone` — skip cloning if optispeech is already present
- `--skip-install` — skip dependency installation
- `--val-percent 10` — validation split percentage (default: 10)

### 3. Train

```bash
# Single GPU
uv run train --batch-size 12 --num-workers 12

# Resume from checkpoint
uv run train --checkpoint last.ckpt

# Multi-GPU (DDP)
uv run train --multi-gpu --devices "[0,1,2,3]" --num-workers 48

# Download release artifacts first, then train
uv run train --download-release
```

### 4. Export to ONNX

```bash
uv run export-model path/to/checkpoint.ckpt --output last.onnx

# Export and test inference
uv run export-model path/to/checkpoint.ckpt --test-text "તમારું ગુજરાતી લખાણ અહીં"
```

## Training Performance

- ~1 min 30 sec per epoch on NVIDIA RTX 4090
- Batch size: 14
- At 999 epochs (~402K steps) the model achieves decent results

## Docker (Inference)

```bash
docker build -t guj-tts .
docker run -p 7860:7860 guj-tts
```

## Thanks ❤️
Special thanks to [gravityml](https://github.com/gravityml) for sponsoring compute resources.
