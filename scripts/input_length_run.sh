#!/bin/bash

SCRIPT_PATH="train.py"

# 检查脚本是否存在
if [ ! -f "$SCRIPT_PATH" ]; then
    echo "Error: $SCRIPT_PATH not found!"
    exit 1
fi

# 固定使用 smooth_l1，对比不同的输入序列长度
SEQ_LENS=(24 48 96 192)
FIXED_LOSS="smooth_l1"

# 创建日志目录
mkdir -p logs

echo "========================================================"
echo "开始并发实验: 固定 Loss=${FIXED_LOSS}"
echo "对比序列长度: ${SEQ_LENS[*]}"
echo "========================================================"

for seq in "${SEQ_LENS[@]}"; do
    echo ">>> [启动任务] Seq_Len: $seq | Loss: ${FIXED_LOSS}"
    
    # 后台运行训练任务
    # 输出重定向至 logs/train_seq_长度.log
    python $SCRIPT_PATH \
        --seq_len $seq \
        --pred_len 24 \
        --batch_size 32 \
        --epochs 300 \
        --patience 5 \
        --lr 0.001 \
        --input_channels 1 \
        --extra_channels 5 \
        --static_channels 1 \
        --hidden_channels 32 \
        --data_path "datesets/2021031606_TimeXer.csv" \
        --loss ${FIXED_LOSS} \
        --capacity 99000 \
        --use_norm \
        --use_scheduler \
        --normalize_before False \
        --norm_type "layer" > "logs/train_seq_${seq}.log" 2>&1 &
        
    # 暂停 5 秒，确保 checkpoints 文件夹的时间戳不会冲突
    sleep 5
done

echo "--------------------------------------------------------"
echo "任务已全部进入后台。请使用以下命令监控进度："
echo "tail -f logs/train_seq_192.log"
echo "--------------------------------------------------------"

# 等待所有并发任务结束
wait

echo "========================================================"
echo "所有序列长度对比实验已完成！"
echo "结果请查看 checkpoints/ 目录下各时间戳文件夹中的 metrics.json"
echo "========================================================"