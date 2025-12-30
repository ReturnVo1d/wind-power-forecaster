#!/bin/bash

SCRIPT_PATH="train.py"

if [ ! -f "$SCRIPT_PATH" ]; then
    echo "Error: $SCRIPT_PATH not found!"
    exit 1
fi

echo "Running training script..."

python $SCRIPT_PATH \
    --seq_len 24 \
    --pred_len 24 \
    --batch_size 32 \
    --epochs 300 \
    --patience 30 \
    --lr 0.001 \
    --input_channels 1 \
    --extra_channels 5 \
    --static_channels 1 \
    --hidden_channels 32 \
    --data_path "datesets/2021031606_TimeXer.csv" \
    --loss smooth_l1 \
    --capacity 99000 \
    # --use_norm \
    # --use_scheduler 