#多loss消融对比
#!/bin/bash

SCRIPT_PATH="train.py"

# 检查脚本是否存在
if [ ! -f "$SCRIPT_PATH" ]; then
    echo "Error: $SCRIPT_PATH not found!"
    exit 1
fi

# 对比的 Loss 列表
LOSSES=( "huber" "smooth_l1")

# 创建一个临时日志目录
mkdir -p logs

echo "========================================================"
echo "开始并发训练: ${#LOSSES[@]} 个任务"
echo "优化策略：[b] 调大调度器耐心值 | [c] 增加模型深度与宽度"
echo "========================================================"

for loss in "${LOSSES[@]}"; do
    echo ">>> [启动任务] Loss: $loss"
    
    # 后台运行 python 命令
    python $SCRIPT_PATH \
        --seq_len 4 \
        --pred_len 24 \
        --batch_size 32 \
        --epochs 300 \
        --patience 50 \
        --lr 0.001 \
        --input_channels 1 \
        --extra_channels 5 \
        --static_channels 1 \
        --data_path "datesets/2021031606_TimeXer.csv" \
        --loss $loss \
        --capacity 99000 \
        --use_norm \
        --dropout 0.3 \
        --use_scheduler \
        --sched_factor 0.5 \
        --sched_patience 15 \
        --hidden_channels 128 \
        --num_blocks 4 \
        --normalize_before False \
        --norm_type "layer" > "logs/train_${loss}.log" 2>&1 &
        
    # 暂停 10 秒，增加复杂度后初始化稍慢，建议稍微延长间隔
    sleep 10
done

echo "所有任务已后台启动。请注意监控显存占用（nvidia-smi）。"
echo "等待所有任务结束..."

wait

echo "========================================================"
echo "所有并发训练任务已完成！"
echo "========================================================"