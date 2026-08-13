#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Select the physical host GPU. Override at launch if needed, for example:
# CUDA_VISIBLE_DEVICES=1 ./train_action_expert.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export NUM_GPUS=1

# This only starts training when this script is explicitly executed.
# run_gr00t supplies the dataset and output bind mounts.
exec "$SCRIPT_DIR/run_gr00t" bash -lc '
    exec uv run python gr00t/experiment/launch_finetune.py \
        --base-model-path nvidia/GR00T-N1.7-3B \
        --dataset-path /datasets/4_augment \
        --extra-dataset-paths /datasets/5_augment /datasets/6_augment \
        --embodiment-tag NEW_EMBODIMENT \
        --modality-config-path examples/Piper/piper_config.py \
        --no-tune-llm \
        --no-tune-visual \
        --tune-projector \
        --tune-diffusion-model \
        --num-gpus 1 \
        --output-dir /outputs/piper_1.7_action_expert \
        --save-total-limit 10 \
        --save-steps 2000 \
        --max-steps 20000 \
        --global-batch-size 32 \
        --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
        --dataloader-num-workers 4
'
