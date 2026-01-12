#!/bin/bash

SCRIPT_PATH="train.py"
TEST_SCRIPT_1="all_test/power_predict_sequential.py"
TEST_SCRIPT_2="all_test/energy_forecast.py"

if [ ! -f "$SCRIPT_PATH" ]; then
    echo "Error: $SCRIPT_PATH not found!"
    exit 1
fi

mkdir -p checkpoints
mkdir -p logs

# ================= 0. 定义消融实验参数 =================
ABLATION_KEY="loss"
ABLATION_VALUES=("smooth_l1")

# ================= 1. 创建时间标记 =================
TOUCH_FILE=".script_start_marker"
touch "$TOUCH_FILE"

# ================= 2. 场站配置列表 =================
STATION_CONFIGS=(
    # "1301110503:49500.0"
    '1110027:148500'
    '1304160701:96000'
    '1304160704:80000'
    '1304160706:36000'
    '1304160707:90000'
    '1671300:99000'
    '1671301:132000'
    '2021032203:50000'
    '20241218002:210000'
    '655600:99000'
    '655601:141000'
    '655610:155600'
    )
echo "========================================================"
echo "开始全自动消融实验 "
echo "消融目标: $ABLATION_KEY -> [${ABLATION_VALUES[*]}]"
echo "========================================================"

for config in "${STATION_CONFIGS[@]}"; do
    STATION_ID=$(echo $config | cut -d: -f1)
    CAPACITY=$(echo $config | cut -d: -f2)

    if [ -z "$STATION_ID" ] || [ -z "$CAPACITY" ]; then
        continue
    fi
    
    echo "--------------------------------------------------------"
    echo ">>> [当前场站] $STATION_ID (Cap: $CAPACITY)"
    echo "--------------------------------------------------------"

    for val in "${ABLATION_VALUES[@]}"; do
        
        DATA_PATH="datasets/${STATION_ID}/${STATION_ID}.csv"
        LOG_FILE="logs/train_${STATION_ID}_${ABLATION_KEY}${val}.log"

        echo "   -> 启动任务: $ABLATION_KEY = $val"

        # 【固定参数配置】
        # seq_len=8 (第一轮胜出)
        # hidden_channels=32 (第二轮胜出)
        # num_blocks 设个默认值4，但会被最后的 --$ABLATION_KEY 覆盖
        python $SCRIPT_PATH \
            --seq_len  1 \
            --hidden_channels 64 \
            --pred_len 120 \
            --batch_size 32 \
            --epochs 300 \
            --patience 15 \
            --lr 0.0005 \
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
            --num_blocks 4 \
            --normalize_before True \
            --norm_type "layer" \
            --station_id $STATION_ID\
            --$ABLATION_KEY $val > "$LOG_FILE" 2>&1 &
            
        sleep 7
    done

    # echo "   ... 正在等待场站 $STATION_ID 的所有训练任务完成 ..."
    # wait
    # echo "   >>> 场站 $STATION_ID 处理完毕。"
    # echo ""
done
wait
echo "========================================================"
echo "所有训练结束。开始自动执行测试脚本..."
echo "========================================================"

# 【修复处】：这里的 printf 引号已修正，确保 | 被视为文本
printf "%-25s | %-12s | %-12s | %-10s | %s\n" "Model Dir" "Station" "Param($ABLATION_KEY)" "Train Acc" "Auto-Test Status"
echo "--------------------------------------------------------------------------------------------------"

# ================= 3. 查找新增模型并自动测试 =================

NEW_DIRS=$(find checkpoints -mindepth 1 -maxdepth 1 -type d -newer "$TOUCH_FILE")

if [ -z "$NEW_DIRS" ]; then
    echo "未检测到新生成的模型目录。"
else
    for dir_path in $NEW_DIRS; do
        dir_name=$(basename "$dir_path")
        METRICS_FILE="$dir_path/metrics.json"
        CONFIG_FILE="$dir_path/config.json"
        
        STATION_ID="Unknown"
        TRAIN_ACC="N/A"
        PARAM_VAL="N/A"
        
        # 1. 解析 metrics.json
        if [ -f "$METRICS_FILE" ]; then
            EVAL_INFO=$(python3 -c "import json; 
try:
    d = json.load(open('$METRICS_FILE'))
    print(f\"{d.get('station_id', 'Unknown')}|{d.get('accuracy', 0.0):.2f}\")
except: print('Unknown|0.00')")
            STATION_ID=$(echo $EVAL_INFO | cut -d'|' -f1)
            TRAIN_ACC=$(echo $EVAL_INFO | cut -d'|' -f2)
        fi

        # 2. 解析 config.json 获取消融参数实际值
        if [ -f "$CONFIG_FILE" ]; then
            PARAM_VAL=$(python3 -c "import json, sys; 
key = '$ABLATION_KEY'; 
try:
    d = json.load(open('$CONFIG_FILE'))
    print(d.get(key, 'N/A'))
except: print('N/A')")
        fi
        
        # 3. 执行测试
        TEST_MSG=""
        
        # 构建测试用的数据集路径
        TEST_DATA_PATH="datasets/${STATION_ID}/${STATION_ID}.csv"
        TEST_DATA_PATH1="datasets/${STATION_ID}/forecast"
        # Test 1: Sequential
        # [修改点] 添加了 --data_path 参数
        if python $TEST_SCRIPT_1 --checkpoint_dir "$dir_path" --data_path "$TEST_DATA_PATH" > /dev/null 2>&1; then
            TEST_MSG="Seq:OK"
        else
            TEST_MSG="Seq:Fail"
        fi

        # Test 2: Forecast
        # [修改点] 添加了 --data_path 参数
        if python $TEST_SCRIPT_2 --checkpoint_dir "$dir_path" --data_path "$TEST_DATA_PATH1" > /dev/null 2>&1; then
            TEST_MSG="$TEST_MSG | Fcst:OK"
        else
            TEST_MSG="$TEST_MSG | Fcst:Fail"
        fi

        printf "%-25s | %-12s | %-12s | %-10s | %s\n" "$dir_name" "$STATION_ID" "$PARAM_VAL" "${TRAIN_ACC}%" "$TEST_MSG"
        
    done
fi

rm "$TOUCH_FILE"
echo "========================================================"
echo "全自动流程结束。"