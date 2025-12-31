#!/bin/bash

SCRIPT_PATH="train.py"

# 检查脚本是否存在
if [ ! -f "$SCRIPT_PATH" ]; then
    echo "Error: $SCRIPT_PATH not found!"
    exit 1
fi

# 定义要对比的 Loss 列表
LOSSES=("mse" "mae" "huber" "smooth_l1")

# 创建一个临时日志目录，用于存放正在运行的任务的控制台输出
mkdir -p logs

echo "========================================================"
echo "开始并发训练: ${#LOSSES[@]} 个任务"
echo "日志将实时保存在 logs/ 文件夹下"
echo "========================================================"

for loss in "${LOSSES[@]}"; do
    echo ">>> [启动任务] Loss: $loss"
    
    # 后台运行 python 命令
    # 1. 添加了 --use_norm 和 --use_scheduler (符合当前版本最佳实践)
    # 2. 将输出重定向到 logs/ 文件夹
    python $SCRIPT_PATH \
        --seq_len 24 \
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
        --loss $loss \
        --capacity 99000 \
        --use_norm \
        --hidden_channels 128\
        --num_blocks 4\
        --use_scheduler > "logs/train_${loss}.log" 2>&1 &
        
    # 暂停 5 秒，防止不同任务生成的时间戳文件夹重名
    sleep 5
done

echo "所有任务已后台启动，正在运行中..."
echo "请使用 'tail -f logs/train_mse.log' 查看具体日志"
echo "等待所有任务结束..."

# 等待所有后台任务完成
wait

echo "========================================================"
echo "所有并发训练任务已完成！"
echo "请去 checkpoints/ 文件夹查看详细结果"
echo "========================================================"