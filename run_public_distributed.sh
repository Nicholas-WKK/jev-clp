#!/usr/bin/env bash
# First cd to this repository directory and activate the documented environment.
set -euo pipefail
if [ "$#" -ne 3 ]; then
    echo 'Usage: bash run_public_distributed.sh MODEL_DIR VISION_SUITE OUT_DIR' >&2
    exit 2
fi
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
torchrun --standalone --nproc_per_node="${NPROC:-8}" scripts/evaluate_public.py \
    --model "$1" --suite "$2" --out "$3" --batch "${BATCH_SIZE:-4}"
