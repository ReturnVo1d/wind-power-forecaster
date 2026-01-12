#!/bin/bash

# =================================================================
# TSMixer (TSMixerExt) Training Script
# Configured with optimal hyperparameters (Long Term)
# =================================================================

# export CUDA_VISIBLE_DEVICES=0  

DATA_PATH="datasets/1301110503/1301110503.csv"

SEQ_LEN=1
PRED_LEN=120

INPUT_CHANNELS=1      # 历史输入通道数
STATIC_CHANNELS=1     # 静态特征通道数
HIDDEN_CHANNELS=128   # 隐藏层维度
NUM_BLOCKS=4          # Mixer块的数量
DROPOUT=0.3           # Dropout比率
NORM_TYPE="layer"     # Normalization类型 (batch 或 layer)

BATCH_SIZE=32
EPOCHS=300
PATIENCE=15
LR=0.0005
LOSS="huber"          # 损失函数类型
CAPACITY=49500.0      # 特定业务容量参数

SCHED_PATIENCE=5
SCHED_FACTOR=0.5

mkdir -p $(dirname "$MODEL_SAVE_PATH")

echo "Starting training job..."
echo "Model will be saved to: $MODEL_SAVE_PATH"

python train.py \
    --data_path "$DATA_PATH" \
    --seq_len $SEQ_LEN \
    --pred_len $PRED_LEN \
    --input_channels $INPUT_CHANNELS \
    --static_channels $STATIC_CHANNELS \
    --hidden_channels $HIDDEN_CHANNELS \
    --num_blocks $NUM_BLOCKS \
    --dropout $DROPOUT \
    --norm_type "$NORM_TYPE" \
    --normalize_before True \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --patience $PATIENCE \
    --lr $LR \
    --loss "$LOSS" \
    --capacity $CAPACITY \
    --use_scheduler \
    --sched_patience $SCHED_PATIENCE \
    --sched_factor $SCHED_FACTOR \
    --use_norm

if [ $? -eq 0 ]; then
    echo "Training completed successfully."
else
    echo "Training failed."
    exit 1
fi