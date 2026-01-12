import os
import numpy as np
import pandas as pd
import warnings
import argparse

# 忽略插值可能产生的无关警告
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. 全局配置参数
# ==============================================================================
DEFAULT_TOP_N = 1
DEFAULT_PHYSICS = True


# 如果某列特征缺失超过 10%，则直接剔除
MISSING_THRESHOLD = 0.10 

# 物理特征关键字 (模糊匹配，强制保留)
PHYSICS_KEYWORDS = [
    'ec1d_l_abs_speed100',  # 100m 风速
    'ec1d_l_u100',          # 100m U分量
    'ec1d_l_v100',          # 100m V分量
    'ec1d_l_t2m',           # 2m 温度 (空气密度相关)
    'ec1d_l_sp',            # 地表气压 (空气密度相关)
]

# 最终输出列名
TARGET_COL_NAME_FINAL = 'OT'   # 最终输出的功率列名
TIME_COL_NAME_FINAL = 'date'   # 最终输出的时间列名

# ==============================================================================
# 2. 核心处理逻辑
# ==============================================================================

def load_and_preprocess(file_path):
    """
    读取单文件(包含气象+功率)，识别关键列，并做基础清洗
    """
    print(f"  -> 读取数据: {os.path.basename(file_path)}")
    try:
        df = pd.read_csv(file_path, encoding='GBK')
    except:
        df = pd.read_csv(file_path, encoding='UTF-8', errors='ignore')
    
    df.columns = df.columns.str.strip()

    # --- 1. 识别时间列 ---
    time_col = None
    possible_time_names = ['valid_time_bjtz', 'Forecast_Time', '预测时间', 'datatime', 'Time', 'time', 'date', 'Date']
    
    for name in possible_time_names:
        if name in df.columns:
            time_col = name
            break
    
    if time_col is None:
        time_col = df.columns[0]
        print(f"     [警告] 未找到已知时间列，尝试使用第一列: {time_col}")
    else:
        print(f"     [提示] 时间列识别为: {time_col}")

    # --- 2. 识别功率列 ---
    power_col = None
    possible_powers = ['total_power', 'scada_power', 'power', 'Power', 'Active_Power', '实发功率']
    for p in possible_powers:
        if p in df.columns:
            power_col = p
            break
            
    if not power_col:
        raise KeyError(f"未找到功率列 (期望: total_power 等)，现有列: {df.columns.tolist()[:5]}...")
    
    print(f"     [提示] 功率列识别为: {power_col}")

    # --- 3. 统一列名与格式转换 ---
    df.rename(columns={time_col: 'date', power_col: 'target_power'}, inplace=True)
    
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    
    # 确保目标功率是数值型
    df['target_power'] = pd.to_numeric(df['target_power'], errors='coerce')
    
    # 删除时间或功率为空的行 (行级清洗)
    df.dropna(subset=['date', 'target_power'], inplace=True)
    
    # 设置时间索引并排序
    df = df.set_index('date').sort_index()

    # 将所有特征列转为数值型，无法转换的变为NaN
    df = df.apply(pd.to_numeric, errors='coerce')

    # ================= [核心修改 Point 1 & 3] =================
    # 在插值之前，先检查缺失率。如果缺失太多，直接扔掉，避免生成虚假数据。
    
    # 计算缺失率
    missing_series = df.isnull().mean()
    
    # 筛选出需要保留的列 (缺失率 <= 阈值)
    # 注意：务必保留 target_power，如果它缺失也高，说明标签数据有问题，会在后面报错
    cols_to_keep = missing_series[missing_series <= MISSING_THRESHOLD].index.tolist()
    
    # 找出被剔除的列
    dropped_cols = list(set(df.columns) - set(cols_to_keep))
    if dropped_cols:
        print(f"     [质量控制] 剔除高缺失率特征 (>{MISSING_THRESHOLD*100}%): {dropped_cols}")
        df = df[cols_to_keep]
    else:
        print(f"     [质量控制] 所有特征缺失率均达标 (<= {MISSING_THRESHOLD*100}%)")

    if 'target_power' not in df.columns:
        raise ValueError("错误：目标功率列缺失率过高，已被剔除，无法制作数据集。")
    # ========================================================

    # --- 4. 基础清洗 (插值) ---
    # 功率修正（去负值）
    df['target_power'] = df['target_power'].clip(lower=0)
    
    # 线性插值处理缺失值 (此时只对低缺失率的列进行插值，数据质量有保证)
    df = df.interpolate(method='linear', limit_direction='both')
    df = df.fillna(method='bfill').fillna(method='ffill')
    
    # 移除全空列 (作为最后一道防线)
    df.dropna(axis=1, how='all', inplace=True)
    
    return df

def process_station(station_id, dataset_root, top_n, enable_physics):
    print(f"\n[{station_id}] 开始处理...")
    
    # --- 路径构建 ---
    input_path = os.path.join(dataset_root, 'origin_csv', f'{station_id}.csv')
    
    output_dir = os.path.join(dataset_root, station_id)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"  -> 创建目录: {output_dir}")
        
    output_path = os.path.join(output_dir, f'{station_id}.csv')

    # --- 检查输入文件 ---
    if not os.path.exists(input_path):
        print(f"错误: 输入文件不存在 {input_path}")
        print(f"请检查文件是否位于: {os.path.abspath(input_path)}")
        return

    # --- 加载与清洗 ---
    try:
        df = load_and_preprocess(input_path)
    except Exception as e:
        print(f"文件处理失败: {e}")
        return

    # --- 特征筛选 (Top N) ---
    print(f"  -> 正在从 {df.shape[1]-1} 个特征中筛选 Top {top_n}...")
    
    numeric_df = df.select_dtypes(include=[np.number])
    
    if 'target_power' not in numeric_df.columns:
        print("错误: 目标列丢失，无法计算相关性")
        return

    # 计算相关性 (基于已经过滤掉垃圾列的数据)
    correlations = numeric_df.corrwith(numeric_df['target_power']).abs()
    feature_corrs = correlations.drop('target_power', errors='ignore')
    
    # 选取 Top N
    selected_features = feature_corrs.nlargest(top_n).index.tolist()
    
    # --- 物理特征强制保留 ---
    if enable_physics:
        all_cols = df.columns.tolist()
        for keyword in PHYSICS_KEYWORDS:
            # 模糊匹配：列名包含关键字即保留
            matched = [c for c in all_cols if keyword in c and c != 'target_power']
            for m in matched:
                # 只有当该列存在于清洗后的数据中 (即没被当成垃圾剔除) 才添加
                if m not in selected_features and m in feature_corrs.index:
                    selected_features.append(m)
    
    # 去重并排序
    selected_features = list(set(selected_features))
    selected_features.sort()
    
    print(f"  -> 最终选中特征 ({len(selected_features)}个): {selected_features}")

    # --- 构建最终输出 ---
    final_cols = selected_features + ['target_power']
    df_final = df[final_cols].copy()
    
    # 重命名列
    df_final.rename(columns={'target_power': TARGET_COL_NAME_FINAL}, inplace=True)
    
    # 重置索引，将时间变为第一列
    df_final = df_final.reset_index()
    df_final.rename(columns={'index': TIME_COL_NAME_FINAL, 'date': TIME_COL_NAME_FINAL}, inplace=True)
    
    # 保存
    df_final.to_csv(output_path, index=False)
    print(f"  -> 保存成功: {output_path}")
    print("-" * 50)

def main():
    parser = argparse.ArgumentParser(description="批量生成TSMixer训练数据集(Origin CSV 模式)")
    
    parser.add_argument('--root', type=str, default='datasets', help="数据集根目录路径 (包含 origin_csv 文件夹)")
    parser.add_argument('--stations', type=str, nargs='+', required=True, help="场站ID列表")
    parser.add_argument('--top_n', type=int, default=DEFAULT_TOP_N, help="保留相关性最高的特征数量")
    
    # 默认开启物理，加flag关闭
    parser.add_argument('--no_physics', action='store_true', default=False, help="关闭物理特征强制保留")

    args = parser.parse_args()

    print("==========================================")
    print("      数据集生成工具 (严谨质控版)")
    print(f"      根目录: {args.root}")
    print(f"      缺失率阈值: {MISSING_THRESHOLD*100}%")
    print("==========================================")

    for station in args.stations:
        process_station(
            station_id=station, 
            dataset_root=args.root, 
            top_n=args.top_n, 
            enable_physics=not args.no_physics
        )
    
    print("\n所有任务处理完成。")

if __name__ == "__main__":
    main()