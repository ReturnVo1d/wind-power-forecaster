#!/bin/bash

SCRIPT_PATH="train.py"

if [ ! -f "$SCRIPT_PATH" ]; then
    echo "Error: $SCRIPT_PATH not found!"
    exit 1
fi

mkdir -p checkpoints
mkdir -p logs

# ================= [修复核心] 1. 创建时间标记 =================
# 创建一个临时文件，作为“现在的时刻”
# 所有在此之后生成的文件夹，都会比这个文件“新”
TOUCH_FILE=".script_start_marker"
touch "$TOUCH_FILE"

# ================= 2. 场站配置列表 =================
STATION_CONFIGS=(
    "20221129011:49500.0"
    "2021031609:50400.0"
    "2021031607:50400.0"
    "2021122801:303200.0"
    "2021122802:303200.0"
)

echo "========================================================"
echo "开始批量训练任务 (共 ${#STATION_CONFIGS[@]} 个)"
echo "========================================================"

for config in "${STATION_CONFIGS[@]}"; do
    STATION_ID=$(echo $config | cut -d: -f1)
    CAPACITY=$(echo $config | cut -d: -f2)

    if [ -z "$STATION_ID" ] || [ -z "$CAPACITY" ]; then
        continue
    fi

    DATA_PATH="datasets/${STATION_ID}/${STATION_ID}.csv"
    LOG_FILE="logs/train_${STATION_ID}.log"

    echo ">>> [启动] $STATION_ID (Cap: $CAPACITY)"

    python $SCRIPT_PATH \
        --seq_len 1 \
        --pred_len 24 \
        --batch_size 32 \
        --epochs 300 \
        --patience 15 \
        --lr 0.0001 \
        --input_channels 1 \
        --static_channels 1 \
        --data_path "$DATA_PATH" \
        --loss "smooth_l1" \
        --capacity $CAPACITY \
        --use_norm \
        --dropout 0.3 \
        --use_scheduler \
        --sched_factor 0.5 \
        --sched_patience 5 \
        --hidden_channels 64 \
        --num_blocks 4 \
        --normalize_before True \
        --norm_type "layer" > "$LOG_FILE" 2>&1 &

    sleep 5
done

echo "--------------------------------------------------------"
echo "所有任务已启动，正在等待完成..."
wait

echo "========================================================"
echo "任务结束。以下是本次运行【新增】的模型指标："
echo "========================================================"
printf "%-25s | %-15s | %s\n" "Directory" "Station ID" "Accuracy"
echo "------------------------------------------------------------------"

# ================= [修复核心] 3. 查找比标记文件更新的目录 =================

# find语法解释：
# checkpoints   : 在此目录下查找
# -mindepth 1   : 不包含 checkpoints 目录本身
# -maxdepth 1   : 只看第一层子目录
# -type d       : 只查找目录
# -newer $TOUCH_FILE : 关键！只找比标记文件更新的
NEW_DIRS=$(find checkpoints -mindepth 1 -maxdepth 1 -type d -newer "$TOUCH_FILE")

# 检查是否为空
if [ -z "$NEW_DIRS" ]; then
    echo "未检测到新生成的模型目录。"
else
    for dir_path in $NEW_DIRS; do
        # dir_path 是类似 checkpoints/20260106_xxx 的路径
        # 我们只想要文件名
        dir_name=$(basename "$dir_path")
        
        METRICS_FILE="$dir_path/metrics.json"
        
        if [ -f "$METRICS_FILE" ]; then
            # Python 解析
            RESULT=$(python3 -c "import json, sys; 
try:
    data = json.load(open('$METRICS_FILE'))
    sid = str(data.get('station_id', 'Unknown'))
    acc = float(data.get('accuracy', 0.0))
    print(f'{sid:<15} | {acc:.2f}%')
except Exception:
    print('Parse Error       | 0.00%')" 2>/dev/null)
            
            printf "%-25s | %s\n" "$dir_name" "$RESULT"
        else
            printf "%-25s | %-15s | %s\n" "$dir_name" "No Metrics" "N/A"
        fi
    done
fi

# 清理临时文件
rm "$TOUCH_FILE"
echo "========================================================"