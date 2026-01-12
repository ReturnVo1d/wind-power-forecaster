import pandas as pd
import numpy as np
import os
import argparse
import sys

# ================= 配置区域 =================

RATED_CAPACITY = 99000.0

# ===========================================

def load_prediction_file(filepath):
    """
    读取预测的 TXT 文件 (Tab分隔)
    """
    if not os.path.exists(filepath):
        print(f"[Error] 预测文件不存在: {filepath}")
        sys.exit(1)
        
    try:
        # 读取 TXT，分隔符为 \t
        df = pd.read_csv(filepath, sep='\t')
        
        # 解析时间列 DATETIME (格式 YYYYMMDDHHMM)
        df['parsed_time'] = pd.to_datetime(df['DATETIME'], format='%Y%m%d%H%M')
        
        # 只保留需要的列
        df = df[['parsed_time', 'ACTIVEPOWER']]
        df.rename(columns={'ACTIVEPOWER': 'pred_power'}, inplace=True)
        
        return df
    except Exception as e:
        print(f"[Error] 读取预测文件失败: {e}")
        sys.exit(1)

def load_ground_truth_file(filepath):
    """
    读取真实功率 CSV 文件
    列: dtime, winds, instant
    """
    if not os.path.exists(filepath):
        print(f"[Error] 真实值文件不存在: {filepath}")
        sys.exit(1)
    
    try:
        # 尝试读取，处理可能的编码问题
        try:
            df = pd.read_csv(filepath)
        except UnicodeDecodeError:
            df = pd.read_csv(filepath, encoding='gbk')
            
        # 清洗列名 (去除可能存在的空格)
        df.columns = df.columns.str.strip()
        
        # 确认列名存在
        required_cols = ['dtime', 'instant']
        for col in required_cols:
            if col not in df.columns:
                print(f"[Error] CSV文件缺少列: {col}。现有列: {df.columns.tolist()}")
                sys.exit(1)
        
        # 解析时间列 dtime
        # pandas 通常能自动推断 '2025-12-17 00:00:00' 这种格式
        df['parsed_time'] = pd.to_datetime(df['dtime'])
        
        # 只保留需要的列
        df = df[['parsed_time', 'instant']]
        df.rename(columns={'instant': 'true_power'}, inplace=True)
        
        return df
    except Exception as e:
        print(f"[Error] 读取真实值文件失败: {e}")
        sys.exit(1)

def calculate_metrics(df_merged, capacity):
    """
    计算评估指标
    """
    y_true = df_merged['true_power'].values
    y_pred = df_merged['pred_power'].values
    
    # 1. 均方根误差 (RMSE)
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    
    # 2. 平均绝对误差 (MAE)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # 3. 准确率 (Accuracy) - 常用电力行业标准
    # 公式: (1 - RMSE / Capacity) * 100%
    # 注意: 如果 RMSE 很大，准确率可能为负，通常截断在 0
    accuracy = (1 - (rmse / capacity)) * 100
    
    # 4. 合格率 (Qualified Rate) - 举例: 偏差 < 25% Cap 的点占比
    # 这里仅作参考，不同省份考核标准不同
    diff_rate = np.abs(y_true - y_pred) / capacity
    qualified_rate = np.mean(diff_rate <= 0.25) * 100

    return {
        'RMSE': rmse,
        'MAE': mae,
        'Accuracy': accuracy,
        'Qualified_Rate': qualified_rate,
        'Sample_Count': len(df_merged)
    }

def main():
    parser = argparse.ArgumentParser(description="功率预测结果评估脚本")
    parser.add_argument('--pred_file', type=str, default='checkpoints/655600/deploy_results/655600/20250616_655600.txt', help='预测生成的TXT文件路径')
    parser.add_argument('--true_file', type=str, default='datasets/655600/655600_realPower.csv', help='真实功率CSV文件路径')
    parser.add_argument('--capacity', type=float, default=RATED_CAPACITY, help='场站额定容量(kW)')
    
    args = parser.parse_args()
    
    print(f"{'='*40}")
    print(f"开始评估")
    print(f"预测文件: {args.pred_file}")
    print(f"真实文件: {args.true_file}")
    print(f"额定容量: {args.capacity} kW")
    print(f"{'='*40}")

    # 1. 读取数据
    df_pred = load_prediction_file(args.pred_file)
    df_true = load_ground_truth_file(args.true_file)
    
    # 2. 数据对齐 (取交集 Inner Join)
    # 根据解析后的时间列进行合并，自动找出两个文件中时间重叠的部分
    df_merged = pd.merge(df_pred, df_true, on='parsed_time', how='inner')
    
    if df_merged.empty:
        print("[Error] 没有找到时间重叠的数据！请检查两个文件的时间范围是否一致。")
        print(f"预测时间范围: {df_pred['parsed_time'].min()} -> {df_pred['parsed_time'].max()}")
        print(f"真实时间范围: {df_true['parsed_time'].min()} -> {df_true['parsed_time'].max()}")
        return

    # 3. 排序 (确保按时间顺序计算)
    df_merged.sort_values('parsed_time', inplace=True)
    
    # 4. 计算指标
    metrics = calculate_metrics(df_merged, args.capacity)
    
    # 5. 输出结果
    print("\n>>> 评估结果:")
    print(f"对齐样本数: {metrics['Sample_Count']} 个 (覆盖时间段内)")
    print(f"评估时间段: {df_merged['parsed_time'].min()} 至 {df_merged['parsed_time'].max()}")
    print("-" * 30)
    print(f"准确率 (Accuracy): \t{metrics['Accuracy']:.2f} %")
    print(f"RMSE (均方根误差): \t{metrics['RMSE']:.2f} kW")
    print(f"MAE (平均绝对误差): \t{metrics['MAE']:.2f} kW")
    print("-" * 30)

    # # (可选) 将对比数据保存以便查看
    # save_path = "evaluation_comparison.csv"
    # df_merged.to_csv(save_path, index=False)
    # print(f"详细对比数据已保存至: {save_path}")

if __name__ == "__main__":
    main()