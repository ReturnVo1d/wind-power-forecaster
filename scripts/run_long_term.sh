#长期预测
#!/bin/bash

# 脚本路径
SCRIPT_PATH="train.py"

# 数据集路径
DATA_PATH="datasets/1301110503/1301110503.csv"

# 检查脚本是否存在
if [ ! -f "$SCRIPT_PATH" ]; then
    echo "Error: $SCRIPT_PATH not found!"
    exit 1
fi

# 创建日志目录
mkdir -p logs

echo "========================================================"
echo "开始长期预测训练"
echo "Input: 1 point | Output: 184 points (46 days)"
echo "========================================================"

# --- 参数解释 ---
# seq_len 1: 输入长度为1
# pred_len 184: 46天 * (24/6) = 184个点
# extra_channels 物理特征(Speed, U, V, Dir, Temp, Pressure)
# hidden_channels 128: 宽度
# num_blocks 4: 深度
# dropout 0.3: 
# lr 0.0005: 

python $SCRIPT_PATH \
    --seq_len 1 \
    --pred_len 184 \
    --batch_size 32 \
    --epochs 300 \
    --patience 15 \
    --lr 0.0005 \
    --input_channels 1 \
    --extra_channels 6 \
    --static_channels 1 \
    --hidden_channels 128 \
    --num_blocks 4 \
    --dropout 0.3 \
    --data_path "$DATA_PATH" \
    --loss mse \
    --capacity 49500 \
    --use_norm \
    --use_scheduler \
    --sched_patience 5 \
    --sched_factor 0.5 \
    --normalize_before False > "logs/train_long_term.log" 2>&1 &

echo "训练已后台启动！"
echo "请使用 'tail -f logs/train_long_term.log' 查看实时日志"