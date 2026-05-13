# Corneal Confocal 3D Reconstruction Workflow

This repository contains the minimal code needed to train a VoxelMorph-based
corneal confocal image registration model and to run the coarse-to-fine
post-processing workflow for through-focus corneal image stacks.

The code is organized into two parts:

- `src/`: VoxelMorph training, losses, model construction, and preprocessing of
  raw image sequences into `.npz` training volumes.
- `registration/`: image-stack post-processing pipeline, including SIFT/phase
  correlation coarse registration, expanded-canvas placement, dynamic window
  partitioning, ROI selection, ROI coverage checks, and window-level VoxelMorph
  refinement.

No private image data, trained weights, or experiment outputs are included.

## Installation

Python 3.9-3.10 is recommended. Install the dependencies in a virtual
environment:

```bash
pip install -r requirements.txt
```

VoxelMorph and its PyTorch backend must be available. The scripts set
`VXM_BACKEND=pytorch` and `NEURITE_BACKEND=pytorch` automatically where needed.

## Directory Layout

```text
.
|-- train.py
|-- run_train.ps1
|-- run_train.bat
|-- requirements.txt
|-- src/
|   |-- pre_process.py
|   |-- train.py
|   |-- dataset.py
|   |-- models.py
|   `-- losses.py
|-- registration/
|   |-- run_dynamic_windowed_vxm_pipeline.py
|   |-- run_dynamic_window_partition_test.py
|   |-- reconstruction_3d.py
|   `-- src/
|-- data/
|   |-- raw/
|   `-- processed/
|-- models/
`-- outputs/
```

## Preparing Training Data

Place each raw image sequence in its own subfolder under `data/raw/`.
Supported image extensions are handled by `src/pre_process.py`.

```bash
python src/pre_process.py --input-dir data/raw --output-dir data/processed --frame-gap 1
```

The preprocessing step writes one `.npz` volume per sequence to
`data/processed/`. When enabled, offline phase-correlation shifts are saved in
the same `.npz` files and can be reused during training.

## Training

From the repository root:

```bash
python train.py
```

Important parameters are controlled by environment variables:

```bash
VXM_DATA_DIR=data/processed
VXM_MODEL_DIR=experiments/exp_01
VXM_BATCH_SIZE=32
VXM_LR=0.001
VXM_EPOCHS=200
VXM_FRAME_GAP=1
VXM_LOSS_WEIGHT_SIM=1.0
VXM_LOSS_WEIGHT_SMOOTH=0.8
VXM_LOSS_WEIGHT_DIFFEO=0.1
```

On Windows, `run_train.ps1` and `run_train.bat` provide convenience launchers.
The training script writes checkpoints, logs, and `config.json` under
`VXM_MODEL_DIR`.

## Running the Registration Workflow

Place a trained checkpoint at `models/best_model.pt`, or provide another path
with `--model-path`.

```bash
python registration/run_dynamic_windowed_vxm_pipeline.py ^
  --image-dir path/to/input_sequence ^
  --output-root outputs/example_sequence ^
  --model-path models/best_model.pt ^
  --preprocess-method sift ^
  --coarse-canvas-mode expanded ^
  --dynamic-window-mode center_out ^
  --target-window-size 25 ^
  --min-window-size 10 ^
  --max-window-size 40 ^
  --roi-selection-mode content_optimal ^
  --roi-coverage-split-threshold 0.4
```

On Unix-like shells, replace `^` with `\`.

The main outputs are:

- `dynamic_partition/`: coarse-registration records and window summaries.
- `final_sequence/registered_images/`: registered 512 x 512 ROI sequence.
- `final_sequence_expanded/registered_images/`: registered sequence pasted back
  into the expanded global canvas.
- `pipeline_summary.json`: run parameters and output paths.

## Notes

This code is intended to support a reconstruction-oriented workflow, not a
standalone registration benchmark. The VoxelMorph step is used as constrained
local refinement after global coarse placement and dynamic windowing.

The reconstructed stack should be interpreted as a visualization and analysis
representation assembled from registered 2D confocal optical sections. It is not
direct proof of isotropic optical 3D resolution.
