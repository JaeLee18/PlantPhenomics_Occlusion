#!/usr/bin/env bash
# End-to-end reconstruction for a single sample: MCT mask completion -> 3DGS.
# Run from the repository root after `pip install -e .`.
set -euo pipefail

CHECKPOINT="${CHECKPOINT:-checkpoints/my-syn-plant-recon-epoch=49.ckpt}"
DATA_ROOT="${DATA_ROOT:-data}"          # contains partial/{sample_id}_0/...
SAMPLE_ID="${1:-0001}"

# Python binary for the 3DGS conda env. If both stages share one env, omit it.
GS_PYTHON="${GS_PYTHON:-python}"

python -m aoccplant.reconstruct \
    --checkpoint_path "${CHECKPOINT}" \
    --data_root "${DATA_ROOT}" \
    --sample_id "${SAMPLE_ID}" \
    --output_dir "reconstruction_output/${SAMPLE_ID}" \
    --gs_python "${GS_PYTHON}"
