# furid-model

PyTorch training and ONNX export toolkit for open-set fursuit head recognition. It uses AdaFace with EfficientNet or EdgeFace backbones.

This public repository contains source code only. Training data, checkpoints, exported models, and private Release assets are not included.

## Setup

Python 3.11+ and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync
```

## Training

The input is the `chunked_renders` dataset produced by `furid-data-gen`. Each `sample_*` directory is treated as one identity.

```bash
uv run furid-train \
  --config configs/train.yaml \
  --data-root /path/to/chunked_renders \
  --output-dir runs/experiment
```

An EdgeFace configuration is also available at `configs/train_edgeface_xs_112.yaml`.

## Tools

```bash
# Compare two images
uv run furid-compare --help

# Evaluate verification and retrieval quality
uv run furid-eval-pairs --help
uv run furid-find-nearest --help

# Export and benchmark ONNX models
uv run furid-export-onnx --help
uv run furid-bench-onnx --help
```

Supported backbones include `efficientnet_b0`, `efficientnet_b1`, `efficientnet_b2`, and EdgeFace models exposed by the training configuration.
