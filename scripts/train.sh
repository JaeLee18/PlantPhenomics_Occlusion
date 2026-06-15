#!/usr/bin/env bash
# Train the Mask Completion Transformer (MCT).
# Run from the repository root after `pip install -e .`.
set -euo pipefail

# Point this at a dataset containing complete/ and partial/
# (or export AOCCPLANT_DATA_ROOT).
DATA_ROOT="${AOCCPLANT_DATA_ROOT:-/path/to/renderings}"

python -m aoccplant.train \
    --config configs/default.yaml \
    --data_root "${DATA_ROOT}" \
    --checkpoint_dir checkpoints \
    --exp_name synthetic
