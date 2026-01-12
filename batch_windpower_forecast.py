import pandas as pd
import os
import sys
import argparse
from types import SimpleNamespace # 用于创建类似 argparse 的对象

# ================= 全局配置 =================
# 场站列表配置文件路径
TRAIN_CONFIG_PATH = "train_config.txt" 

# 基础目录配置
BASE_CHECKPOINT_ROOT = "checkpoints"
BASE_DATASET_ROOT = "datasets"
#这两个基础目录在使用的时候会自动拼接‘/场站id’，按需修改
# ===========================================

# 尝试导入预测模块
# 确保 windpower_forecast.py 在同一目录下
try:
    from windpower_forecast import forecast
except ImportError:
    print("Error: 找不到 windpower_forecast.py，请确保它在当前目录下。")
    sys.exit(1)

def load_station_config(config_path):
    """
    读取场站配置文件
    假设格式为: wfid plantname cap (空格或Tab分隔)
    """
    if not os.path.exists(config_path):
        print(f"Error: 配置文件不存在: {config_path}")
        sys.exit(1)
        
    try:
        # 使用 sep='\s+' 可以自动处理空格或 Tab 分隔
        # dtype={'wfid': str} 确保 ID 被读取为字符串，防止前导0丢失
        df = pd.read_csv(config_path, sep='\s+', dtype={'wfid': str})
        return df
    except Exception as e:
        print(f"Error: 读取配置文件失败: {e}")
        sys.exit(1)

def main(day: int):
    """
    批量运行主函数
    Args:
        day (int): 时间偏移量
    """
    print(f"{'='*50}")
    print(f"开始批量预测任务 | Day Offset: {day}")
    print(f"读取配置: {TRAIN_CONFIG_PATH}")
    print(f"{'='*50}")

    # 1. 获取场站列表
    stations_df = load_station_config(TRAIN_CONFIG_PATH)
    
    if 'wfid' not in stations_df.columns:
        print("Error: 配置文件中缺少 'wfid' 列！")
        return

    total_stations = len(stations_df)
    print(f"共发现 {total_stations} 个场站待处理。\n")

    success_count = 0
    fail_count = 0

    # 2. 遍历每个场站
    for index, row in stations_df.iterrows():
        station_id = str(row['wfid'])
        plant_name = row.get('plantname', 'Unknown')
        
        print(f">>> [{index+1}/{total_stations}] 正在处理场站: {station_id} ({plant_name})")
        
        # 3. 构造该场站的特定参数
        # 假设 checkpoint 目录结构是 checkpoints/{station_id}
        # 如果您的目录结构不同，请修改这里
        station_checkpoint_dir = os.path.join(BASE_CHECKPOINT_ROOT, station_id)
        
        # 结果输出到 checkpoints/{station_id}/deploy_results
        # 您也可以将其修改为统一的一个大输出目录
        station_output_dir = os.path.join(station_checkpoint_dir, "deploy_results")

        # 使用 SimpleNamespace 模拟 argparse 的返回值，以便复用 windpower_forecast.py 的逻辑
        cmd_args = SimpleNamespace(
            checkpoint_root=station_checkpoint_dir,
            dataset_root=BASE_DATASET_ROOT,
            deploy_output_root=station_output_dir,
            day=day
        )
        
        # 4. 执行预测
        try:
            # 调用 windpower_forecast.py 中的 forecast 函数
            forecast(day, cmd_args)
            print(f"  √ 场站 {station_id} 预测流程结束。") # 只要不报错就算流程走通
            success_count += 1
        except Exception as e:
            # 捕获所有未预料的异常，防止打断整个循环
            print(f"  × 场站 {station_id} 发生未知错误！")
            print(f"    错误信息: {e}")
            fail_count += 1
        
        print("-" * 30)

    # 5. 总结
    print(f"\n{'='*50}")
    print(f"批量任务结束")
    print(f"共处理: {total_stations}")
    print(f"无异常: {success_count}")
    print(f"有异常: {fail_count}")
    print(f"{'='*50}")

if __name__ == "__main__":
    # 解析命令行传入的 day 参数
    parser = argparse.ArgumentParser(description="批量风功率预测脚本")
    parser.add_argument('--day', type=int, default=0, help='时间偏移量 (0=今天, 1=昨天)')
    
    args = parser.parse_args()
    
    main(args.day)