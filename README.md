<div align="center">

# A-Occ-Plant: Plant Occluded Point Cloud Completion via Amodal Segmentation

**Jae Joong Lee, Bedrich Benes**

*Plant Phenomics*, 2026

Recovering complete 3D plants from occluded scans: amodal silhouette completion with a
Mask Completion Transformer feeds 3D Gaussian Splatting.

[![Paper](https://img.shields.io/badge/Paper-Plant%20Phenomics-b31b1b.svg)](https://spj.science.org/journal/plantphenomics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<img src="docs/assets/teaser.png" width="100%" alt="A-Occ-Plant pipeline: occluded multi-view silhouettes are encoded into pyramid features and tokens, processed by a hierarchical transformer and decoder to complete the masks, then lifted to a full 3D plant via Gaussian Splatting.">

</div>

---

> **TODO:** add the article DOI/URL when published (update the Paper badge).

## Table of contents

- [Overview](#overview)
- [How it works](#how-it-works)
- [Method](#method)
- [Mask polarity convention](#mask-polarity-convention)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Data](#data)
- [Usage](#usage)
  - [Quick start](#quick-start)
  - [End-to-end reconstruction](#end-to-end-reconstruction)
  - [Mask completion only (Python API)](#mask-completion-only-python-api)
  - [Training](#training)
- [Configuration reference](#configuration-reference)
- [Results](#results)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Overview

Partial plant scans suffer from heavy self-occlusion: leaves and stems hide one another, so
each rendered view contains holes, and a naive 3D reconstruction inherits those holes.
**A-Occ-Plant** is a two-stage pipeline that recovers the full geometry:

1. **Partial scan → occluded silhouettes.** A partial scan yields multi-view 2D binary
   silhouettes with occlusions.
2. **Amodal segmentation / mask completion (MCT).** The **Mask Completion Transformer**
   performs amodal segmentation — completing each occluded silhouette into the full,
   un-occluded mask.
3. **Point cloud completion (3DGS).** The completed masks plus the known camera poses are fed
   to [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) to
   recover the full 3D plant as a `.ply`.

```
 partial scan ──► occluded silhouettes ──►  MCT  ──► completed masks ──►  3DGS  ──► 3D plant (.ply)
                  (multi-view, RGBA)      (this repo)   (+ camera poses)
```

The MCT (stages 1–2) is the contribution implemented in this repository; stage 3 reuses the
standard, unmodified 3DGS implementation, included as a submodule.

## How it works

`aoccplant.reconstruct` is the end-to-end driver. For a single sample it performs:

1. **Load partial masks.** Reads `partial/{sample_id}_0/transforms_{train,test}.json`, opens
   each referenced PNG, converts it to grayscale, resizes to `--image_size`, and binarizes at
   `0.5`. The camera field of view (`camera_angle_x`) is read from the JSON.
2. **Complete masks.** Loads the trained MCT (`InpaintingGAN_V3.load_from_checkpoint`), runs
   the partial masks through it in batches, and thresholds `sigmoid(logits) > 0.5` to obtain
   binary completed masks. A side-by-side `partial_*.png` / `completed_*.png` dump is written
   for inspection.
3. **Prepare 3DGS data.** Writes the completed masks back out in **NeRF-synthetic** layout as
   RGBA PNGs (plant = opaque black, background = transparent) together with the original,
   unchanged `transforms_*.json` camera poses.
4. **Run 3DGS.** Shells out to the submodule's `train.py` with `-w` (white background) so
   transparent pixels composite to white, training a Gaussian Splatting model.
5. **Output.** Locates and reports the resulting `point_cloud.ply`.

## Method

The **Mask Completion Transformer (MCT)** (`aoccplant/models/mct.py`,
`MaskCompletionTransformerV3`) is a hybrid CNN–Transformer that maps a partial binary mask to
a completed one.

- **Encoder** — `ConfigurableConvEncoder`: a multi-stage convolutional pyramid (Conv → GroupNorm
  → ReLU) with stride-2 downsampling between stages. Channel width doubles per stage
  (`base_channels · 2^i`). Configurable `num_stages` and `num_convs_per_stage`.
- **Tokenization** — each stage's feature map is projected to `token_dim` by a 1×1 conv and
  flattened to a token sequence, with optional **learned 2D positional embeddings**.
- **Transformer** — `MemoryEfficientMCTBlock`s process tokens **coarsest → finest**. At each
  stage the tokens self-attend and **cross-attend to the already-processed coarser stage's
  tokens**, propagating global context down the pyramid. Attention uses
  [xFormers](https://github.com/facebookresearch/xformers) `memory_efficient_attention` when
  installed, and otherwise falls back to PyTorch's `scaled_dot_product_attention` (numerically
  equivalent; no behavior change to the trained model).
- **Decoder** — hierarchical `ConvTranspose2d` upsampling with skip fusion from the processed
  per-stage tokens, ending in a 1×1 conv to a single logit channel.
- **I/O** — single-channel binary masks `(B, 1, H, W)`. The network emits **raw logits**;
  apply `torch.sigmoid` externally (training does this for the L1/metric terms; inference
  thresholds `sigmoid > 0.5`).

**Training objective.** Reconstruction-only, a weighted **BCE + L1**:

```
L = mean( weight · BCE_with_logits(logits, target) )
  + l1_lambda · mean( weight · L1(sigmoid(logits), target) )
```

`weight` is `1` everywhere, raised to `black_pixel_weight` on plant pixels
(`target == 0`) when `black_pixel_weight > 1.0`, to counteract background dominance. A
`PatchGANDiscriminator` is constructed for architectural parity / future work but is **never
stepped** — hence the historical `InpaintingGAN_V3` name despite the GAN-free recipe.

**Validation metrics.** IoU (`JaccardIndex`), SSIM, and LPIPS (VGG backbone). Checkpoints are
selected by best (minimum) validation **LPIPS**.

**Default architecture** (see [Configuration reference](#configuration-reference)):

| Setting | Default | Setting | Default |
|---|---|---|---|
| `base_channels` | 64 | `num_stages` | 4 |
| `token_dim` | 256 | `num_convs_per_stage` | 2 |
| `num_heads` | 8 | `num_mct_blocks_per_stage` | 1 |
| `image_size` | 128 | `use_pos_emb` / `use_dropout` | true |

## Mask polarity convention

Polarity is easy to get wrong because it spans three places — keep them consistent if you ever
change it:

| Stage | Plant | Background |
|---|---|---|
| Dataset / MCT tensors (`data/dataset.py`) | `0` | `1` |
| 3DGS RGBA input (`reconstruct.py`) | opaque black, `RGBA(0,0,0,255)` | transparent, `RGBA(0,0,0,0)` |
| 3DGS compositing | — | white (via the `-w` flag) |

So masks are binarized at `0.5` with **plant = 0, background = 1**; `reconstruct.py` inverts
this to alpha (plant becomes opaque) and runs 3DGS with `-w` so the transparent background
composites to white.

## Repository structure

```
A-Occ-Plant/
├── src/aoccplant/              # importable Python package
│   ├── __init__.py             # version
│   ├── models/
│   │   └── mct.py              # MaskCompletionTransformerV3, MCT block, PatchGAN
│   ├── data/
│   │   ├── dataset.py          # PairedImageDataset (complete ↔ occluded pairs)
│   │   └── datamodule.py       # PlantDataModule (LightningDataModule)
│   ├── module.py               # InpaintingGAN_V3 (LightningModule: train/val logic)
│   ├── train.py                # training entry point   → `aoccplant-train`
│   └── reconstruct.py          # end-to-end pipeline    → `aoccplant-reconstruct`
├── configs/default.yaml        # default training configuration
├── scripts/
│   ├── train.sh                # training wrapper
│   └── reconstruct.sh          # reconstruction wrapper
├── data/partial/               # bundled example inference data (10 samples)
├── checkpoints/                # place the trained MCT checkpoint here (git-ignored)
├── docs/assets/                # figures for this README
├── gaussian-splatting/         # 3DGS submodule (graphdeco-inria)
├── pyproject.toml              # package metadata + console scripts
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Requirements

- **OS:** Linux (tested). 3DGS's CUDA rasterizer is most reliable on Linux.
- **GPU:** an NVIDIA GPU with CUDA. Both the MCT and 3DGS run on GPU; 3DGS requires CUDA to
  build its custom extensions.
- **Python:** ≥ 3.9 (3.10 recommended).
- **Two environments** (see below): one for the MCT (PyTorch Lightning), one for 3DGS (its own
  CUDA-compiled dependencies). They can be the same environment if it satisfies both.

Core Python dependencies (pinned in [`requirements.txt`](requirements.txt) / `pyproject.toml`):
`torch`, `torchvision`, `pytorch-lightning`, `torchmetrics`, `lpips`, `numpy`, `Pillow`,
`tqdm`, `pyyaml`, `wandb`; optional `xformers`.

## Installation

### 1. Clone (with submodule)

```bash
git clone --recursive https://github.com/JaeLee18/PlantPhenomics_Occlusion.git
cd PlantPhenomics_Occlusion
# If you forgot --recursive:
git submodule update --init --recursive
```

### 2. MCT environment (mask completion)

```bash
conda create -n aoccplant python=3.10 -y
conda activate aoccplant
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e .                      # installs the aoccplant package + console scripts
# Optional, for memory-efficient attention:
pip install -e ".[xformers]"
```

`pip install -e .` installs the package in editable mode and registers two console scripts,
`aoccplant-train` and `aoccplant-reconstruct`. You can equivalently invoke
`python -m aoccplant.train` / `python -m aoccplant.reconstruct`.

### 3. 3DGS environment (3D reconstruction)

3D Gaussian Splatting has its own CUDA-compiled submodules. Follow the
[gaussian-splatting README](gaussian-splatting/README.md), or:

```bash
conda env create -f gaussian-splatting/environment.yml
conda activate gaussian_splatting
```

The two stages may use **different** Python environments. `aoccplant.reconstruct` launches the
3DGS `train.py` as a subprocess using the interpreter given by `--gs_python`; point it at the
3DGS env's Python (e.g. `/path/to/miniconda3/envs/gaussian_splatting/bin/python`). If one
environment satisfies both stages, omit `--gs_python`.

### 4. Pretrained checkpoint

Download the pretrained MCT checkpoint
([`my-syn-plant-recon-epoch=49.ckpt`](https://drive.google.com/file/d/1oSri77q9Lip4es06iaa_HXzQySZV0Qa5/view?usp=sharing),
≈293 MB) and place it in `checkpoints/`, keeping the filename:

```
checkpoints/my-syn-plant-recon-epoch=49.ckpt
```

The checkpoint is large and **git-ignored** (`*.ckpt`), so it is never committed to the repo.

## Data

> **Important — two different datasets.**
> - **Inference / reconstruction** needs only **partial** (occluded) silhouettes + camera
>   poses. A 10-sample subset ships in `data/partial/`, so you can run the pipeline out of
>   the box. The full occluded set is on
>   [Google Drive](https://drive.google.com/file/d/1g8UIqnZTs8wWHoN_avXEO0DLdVXCJTBO/view?usp=sharing).
> - **Training** needs **paired** data: each occluded silhouette *and* its complete
>   ground-truth mask (the `renderings/` set: `complete/` + `partial/`, ~1045 samples). This
>   is **not** bundled (≈2 GB) — download
>   [`renderings.zip`](https://drive.google.com/file/d/1oxndeuHuHHiPv1cKVzI0-vV-2Wslw7SY/view?usp=sharing),
>   unzip it, and point `--data_root` / `$AOCCPLANT_DATA_ROOT` at the extracted `renderings/`
>   directory.

### Inference layout (NeRF-synthetic format)

```
<data_root>/partial/{sample_id}_0/
├── train/r_*.png              # partial silhouette views (RGBA)
├── test/r_*.png
├── transforms_train.json      # camera poses for the train views
└── transforms_test.json       # camera poses for the test views
```

- The `{sample_id}_0` suffix denotes a particular occlusion realization of `sample_id`.
- Each `transforms_*.json` holds a single `camera_angle_x` (horizontal FOV, radians) and a
  list of `frames`, each with a `file_path` (e.g. `./train/r_0`, no extension) and a 4×4
  `transform_matrix` (camera-to-world). `reconstruct.py` reuses these poses unchanged.

### Training layout

Download [`renderings.zip`](https://drive.google.com/file/d/1oxndeuHuHHiPv1cKVzI0-vV-2Wslw7SY/view?usp=sharing)
(≈2 GB unzipped) and extract it. The training dataset pairs each occluded silhouette with its
complete ground truth:

```
<data_root>/                              # e.g. the renderings/ directory
├── complete/{id}/train/*.png            # full ground-truth silhouettes
└── partial/{id}_0/train/*.png           # occluded counterparts (matching filenames)
```

`PairedImageDataset` **discovers samples** by listing `complete/`, and for each view PNG it
pairs the same-named file under `partial/{id}_0/`; only pairs where both files exist are kept.
The **train/val split is by integer id**: `int(id) <= train_max_id` is training, the rest is
validation (default `train_max_id = 800`, configurable in `aoccplant/data/dataset.py`). With
the released ~1045-sample set this yields **800 train ids / 245 val ids** (≈153.6k / 47k view
pairs). Images are loaded grayscale and binarized at `0.5` (**plant = 0, background = 1**).

Set the location with `--data_root` or the `AOCCPLANT_DATA_ROOT` environment variable. The
subdir/suffix names (`complete`, `partial`, `_0`, `train`) are constructor arguments, so
datasets stored under a different scheme can be read without code changes.

## Usage

All commands are run from the repository root.

### Quick start

Reconstruct one of the bundled examples (requires the checkpoint in `checkpoints/` and a 3DGS
environment):

```bash
conda activate aoccplant
bash scripts/reconstruct.sh 0001
# Output: reconstruction_output/0001/.../point_cloud.ply
```

`scripts/reconstruct.sh` reads `CHECKPOINT`, `DATA_ROOT`, and `GS_PYTHON` from the environment
(with sensible defaults) and takes the sample ID as its first argument.

### End-to-end reconstruction

```bash
python -m aoccplant.reconstruct \
    --checkpoint_path checkpoints/my-syn-plant-recon-epoch=49.ckpt \
    --data_root data \
    --sample_id 0001 \
    --output_dir reconstruction_output/0001 \
    --gs_python /path/to/gaussian_splatting_env/bin/python
```

| Argument | Default | Description |
|---|---|---|
| `--checkpoint_path` | (required) | Trained MCT checkpoint (`.ckpt`) |
| `--data_root` | (required) | Directory containing `partial/` |
| `--sample_id` | (required) | Sample ID to reconstruct (e.g. `0001`) |
| `--image_size` | `128` | Mask-completion resolution |
| `--gs_iterations` | `7000` | 3DGS training iterations |
| `--gs_dir` | `gaussian-splatting` | Path to the 3DGS repo |
| `--gs_python` | `python` | Python binary for the 3DGS environment |
| `--output_dir` | `reconstruction_output` | Output directory |
| `--gpu` | `0` | GPU device ID |

**Output:**

```
reconstruction_output/0001/
├── mask_comparison/            # partial_*.png / completed_*.png pairs (for inspection)
├── gs_data/                    # completed masks in NeRF-synthetic format (fed to 3DGS)
└── gs_model/
    └── point_cloud/iteration_7000/point_cloud.ply   # final 3DGS reconstruction
```

The PLY is a standard 3D Gaussian Splatting file — view it with the official
[SIBR viewer](https://github.com/graphdeco-inria/gaussian-splatting#interactive-viewers) or any
compatible Gaussian Splatting viewer.

### Mask completion only (Python API)

To run just the MCT (no 3DGS) on your own masks:

```python
import torch
from aoccplant.module import InpaintingGAN_V3

model = InpaintingGAN_V3.load_from_checkpoint(
    "checkpoints/my-syn-plant-recon-epoch=49.ckpt"
).eval().cuda()

# mask: (B, 1, H, W) float tensor, binarized with plant=0, background=1
with torch.no_grad():
    logits = model(mask.cuda())            # raw logits
    completed = (torch.sigmoid(logits) > 0.5).float()
```

### Training

```bash
conda activate aoccplant
export AOCCPLANT_DATA_ROOT=/path/to/renderings    # directory with complete/ + partial/

python -m aoccplant.train --config configs/default.yaml
# or: bash scripts/train.sh
```

Any config value can be overridden on the command line, and **CLI flags take precedence over
the YAML**:

```bash
python -m aoccplant.train \
    --config configs/default.yaml \
    --data_root /path/to/paired/dataset \
    --batch_size 8 --image_size 128 --token_dim 256 --num_heads 8 --epochs 50 \
    --checkpoint_dir checkpoints --exp_name synthetic
```

**Logging (Weights & Biases).** Training logs metrics and sample grids
(`partial | generated | complete`) to [W&B](https://wandb.ai/). Run `wandb login` first, or
disable it for a local run:

```bash
export WANDB_MODE=offline      # or: disabled
```

**Multi-GPU.** Training uses DDP (`ddp_find_unused_parameters_true`) and FP16
(`precision=16`). Control device count with `--devices` (`auto`, or an integer like `4`).

**Resume.** Continue from a checkpoint with `--resume_from_checkpoint path/to.ckpt`.

**Checkpoints.** Saved to `{checkpoint_dir}/{exp_name}/plant-recon-{epoch:02d}.ckpt`. The
callback monitors `val/lpips` (mode = min) with `save_top_k=-1` (one checkpoint per epoch).

> **Note:** `LearnedPositionalEmbedding2D` is built for up to 128×128 tokens
> (`aoccplant/models/mct.py`). Training above `--image_size 128` silently clips the positional
> embedding — raise its `max_h` / `max_w` to match.

## Configuration reference

`configs/default.yaml` seeds the defaults for `aoccplant.train`; every key is also a CLI flag.

| Key | Default | Description |
|---|---|---|
| `data_root` | — | Paired-dataset root (or set `$AOCCPLANT_DATA_ROOT`) |
| `checkpoint_dir` | `checkpoints` | Where checkpoints are written |
| `exp_name` | `synthetic` | Run name → checkpoint sub-directory |
| `project_name` | `aoccplant` | W&B project name |
| `lr` | `0.0002` | Adam learning rate |
| `beta1`, `beta2` | `0.5`, `0.999` | Adam betas |
| `l1_lambda` | `2.0` | Weight on the L1 term |
| `black_pixel_weight` | `1.0` | Loss up-weighting on plant (`==0`) pixels; `>1.0` to enable |
| `batch_size` | `8` | Batch size (per process) |
| `image_size` | `128` | Square input resolution |
| `num_workers` | `4` | DataLoader workers |
| `epochs` | `50` | Max epochs |
| `devices` | `auto` | DDP device count (`auto` or int) |
| `base_channels` | `64` | Encoder base width |
| `token_dim` | `256` | Transformer token dimension |
| `num_heads` | `8` | Attention heads |
| `num_stages` | `4` | Encoder/decoder pyramid stages |
| `num_convs_per_stage` | `2` | Conv layers per encoder stage |
| `num_mct_blocks_per_stage` | `1` | MCT blocks per hierarchy level |
| `use_pos_emb` | `true` | Learned 2D positional embeddings |
| `use_dropout` | `true` | Dropout in the FFN |

## Results

<!-- TODO: results table (IoU / SSIM / LPIPS) and qualitative figures from the paper. -->

## Troubleshooting

- **`Warning: xFormers is not available`** — harmless. The model falls back to PyTorch's
  `scaled_dot_product_attention`. Install with `pip install -e ".[xformers]"` for the
  memory-efficient path.
- **3DGS errors / CUDA build failures** — these come from the submodule, not the MCT. Make
  sure you cloned with `--recursive`, then build 3DGS in its own environment per the
  [gaussian-splatting README](gaussian-splatting/README.md).
- **`aoccplant.reconstruct` can't find 3DGS, or imports the wrong CUDA libs** — pass
  `--gs_python` pointing at the 3DGS environment's interpreter, and run from the repo root so
  the default `--gs_dir gaussian-splatting` resolves.
- **W&B prompts for a login / API key at startup** — run `wandb login`, or set
  `WANDB_MODE=offline` (or `disabled`).
- **`No dataset root provided`** during training — set `--data_root` or `$AOCCPLANT_DATA_ROOT`
  to the **paired** dataset (the bundled `data/partial/` is inference-only).
- **The checkpoint filename contains `=`** (`my-syn-plant-recon-epoch=49.ckpt`) — quote the
  path in shells, e.g. `--checkpoint_path "checkpoints/my-syn-plant-recon-epoch=49.ckpt"`.
- **Training above `image_size 128` looks wrong** — raise `max_h`/`max_w` in
  `LearnedPositionalEmbedding2D` (see the note under [Training](#training)).

## Citation

**A-Occ-Plant: Plant Occluded Point Cloud Completion via Amodal Segmentation**
Jae Joong Lee, Bedrich Benes. *Plant Phenomics*, 2026.

A BibTeX entry will be added once the camera-ready version is published.

## Acknowledgements

This project builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
by Kerbl et al. (graphdeco-inria), included here as a submodule and used under its own license.

## License

Released under the [MIT License](LICENSE). The bundled `gaussian-splatting/` submodule is
covered by its own license terms.
