#!/bin/bash

# =================================================================
# 批量数据集生成运行脚本
# =================================================================


DATASET_ROOT="./datasets"


STATIONS=(
    # 2021031606
    "20221129011"
    "2021031609"
    "2021031607"
    "2021122801"
    "2021122802"
)


TOP_N=1      

echo "Starting batch data generation..."
echo "Target Root: $DATASET_ROOT"
echo "Stations to process: ${STATIONS[@]}"

python dataset_generation/short_dataset_process.py \
    --root "$DATASET_ROOT" \
    --stations "${STATIONS[@]}" \
    --top_n $TOP_N \
    $EXTRA_FLAGS

if [ $? -eq 0 ]; then
    echo "=========================================="
    echo "Batch generation completed successfully."
    echo "=========================================="
else
    echo "Error occurred during generation."
    exit 1
fi