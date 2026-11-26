#!/usr/bin/env bash
# First cd to this repository directory and activate the documented environment.
set -euo pipefail
if [ "$#" -ne 3 ]; then
    echo 'Usage: bash run_public.sh MODEL_DIR_OR_HUB_ID VISION_SUITE OUT_DIR' >&2
    exit 2
fi
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
python -m decision_index vision pipeline \
    --dir "$2" --engine jev_clp.engine:VisionEngine --model "$1" \
    --option device=cuda:0 --option max_pixels=1638400 \
    --chunk "${BATCH_SIZE:-4}" --workers 1 --out "$3"
