import os
import numpy as np
import pandas as pd
import warnings

# 忽略插值可能产生的无关警告
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. 全局配置参数
# ==============================================================================
# 路径配置 (请根据实际情况修改)
FORECAST_FILE = r'datasets/origin_csv/晨风风电场 [10].csv' 
POWER_FILE = r'datasets/origin_csv/cleaned_output_2021031606_河南_晨风风电场_99.9.csv'           
OUTPUT_DIR = r'datasets/2021031606/'
OUTPUT_FILENAME = '2021031606.csv'

# 列名映射 (根据您的描述)
FORECAST_COL_MAP = {
    # 时间列
    'time': 'Forecast_Time',       
    'Forecast_Time': 'Forecast_Time',
    '预测时间': 'Forecast_Time',

    # 您的原始列名                 # 标准物理名
    'u100m':                      'Wind_U_100m',
    'v100m':                      'Wind_V_100m',
    'TMP2m':                      'Temperature_2m',
    'psz':                        'Pressure_Surface',
    'DSWRFsfc':                   'Solar_Radiation',
    'UGRD10m':                    'Wind_U_10m',
    'VGRD10m':                    'Wind_V_10m',
    'rh2m':                       'Humidity_2m',
    'PRATEsfc':                   'Precipitation'
}

# 功率文件配置
POWER_TIME_COL = 'datatime'       
POWER_VAL_COL = 'scada_power'     
TARGET_COL_NAME = 'Actual_Power'  

# 特征筛选配置
TOP_N_FEATURES = 5                
ENABLE_PHYSICS_AUGMENTATION = True 

# 强制保留的物理特征
PHYSICS_FEATURES = [
    'WindSpeed_100m',    
    'Wind_U_100m',      
    'Wind_V_100m',       
    'Temperature_2m',    
    'Pressure_Surface'   
]

CRITICAL_UV_COLS = ['Wind_U_100m', 'Wind_V_100m']

# ==============================================================================
# 2. 核心处理函数
# ==============================================================================

def calculate_wind_from_uv(df):
    """根据 U/V 计算合成风速"""
    u_col = 'Wind_U_100m'
    v_col = 'Wind_V_100m'
    spd_col = 'WindSpeed_100m'
    
    if u_col in df.columns and v_col in df.columns:
        df[spd_col] = np.sqrt(df[u_col]**2 + df[v_col]**2)
        print(f"-> 已计算合成风速: {spd_col}")
    return df

def load_ec_forecast(file_path):
    print(f"正在读取 EC 气象数据: {file_path}")
    try:
        df = pd.read_csv(file_path)
    except:
        df = pd.read_csv(file_path, encoding='GBK')

    df.columns = df.columns.str.strip()
    
    # 1. 列名映射
    df = df.rename(columns=FORECAST_COL_MAP)
    
    # 2. 时间解析
    if 'Forecast_Time' not in df.columns:
        possible_times = ['time', 'date', 'datetime', 'Time', 'valid_time']
        for t in possible_times:
            if t in df.columns:
                df.rename(columns={t: 'Forecast_Time'}, inplace=True)
                break
    
    if 'Forecast_Time' not in df.columns:
        raise ValueError("气象文件缺失时间列，请检查 FORECAST_COL_MAP。")

    df['Forecast_Time'] = pd.to_datetime(df['Forecast_Time'], errors='coerce')
    df.dropna(subset=['Forecast_Time'], inplace=True)
    
    # 3. 补全物理量
    df = calculate_wind_from_uv(df)
    
    # 4. 去重并设置索引
    df = df.drop_duplicates(subset=['Forecast_Time'], keep='first')
    df = df.set_index('Forecast_Time').sort_index()
    
    # 检测时间频率 (例如 '1H')
    if len(df) > 2:
        inferred_freq = pd.infer_freq(df.index)
        if inferred_freq is None:
            # 如果自动检测失败，尝试手动计算
            diffs = df.index.to_series().diff().mode()
            if not diffs.empty:
                print(f"-> 检测到 EC 数据时间步长约为: {diffs[0]}")
            else:
                print("-> 警告: 无法自动检测 EC 时间频率，后续可能影响对齐。")
        else:
            print(f"-> 检测到 EC 数据频率: {inferred_freq}")
            
    # 筛选有效列
    valid_cols = [c for c in FORECAST_COL_MAP.values() if c in df.columns and c != 'Forecast_Time']
    if 'WindSpeed_100m' in df.columns:
        valid_cols.append('WindSpeed_100m')
        
    return df[list(set(valid_cols))]

def load_and_resample_power(file_path, target_index):
    """
    读取功率数据，并将其降采样(Resample)到与 target_index (EC数据) 相同的时间频率
    """
    print(f"正在读取并处理功率数据: {file_path}")
    try:
        df = pd.read_csv(file_path)
    except:
        df = pd.read_csv(file_path, encoding='GBK')
    
    df.columns = df.columns.str.strip()
    
    # 重命名列
    if POWER_TIME_COL in df.columns:
        df.rename(columns={POWER_TIME_COL: 'date'}, inplace=True)
    else:
        # 备选
        cols = df.columns
        if 'time' in cols: df.rename(columns={'time': 'date'}, inplace=True)
        elif 'datatime' in cols: df.rename(columns={'datatime': 'date'}, inplace=True)
        
    if POWER_VAL_COL in df.columns:
        df.rename(columns={POWER_VAL_COL: TARGET_COL_NAME}, inplace=True)
        
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df.dropna(subset=['date', TARGET_COL_NAME], inplace=True)
    df = df.set_index('date').sort_index()
    
    # 去除异常值 (<0)
    df[TARGET_COL_NAME] = df[TARGET_COL_NAME].clip(lower=0)
    
    print(f"原始功率数据条数: {len(df)}")
    
    # --- 核心逻辑: 降采样对齐 ---
    # 1. 获取 EC 数据的频率
    if len(target_index) < 2:
        raise ValueError("EC 数据太少，无法计算频率进行对齐。")
        
    # 计算 EC 的时间间隔 (取众数)
    ec_freq = target_index.to_series().diff().mode()[0]
    print(f"-> 对齐目标时间步长: {ec_freq}")
    
    # 2. Resample 功率数据
    # 将功率数据按 EC 的步长进行聚合 (取平均值)
    # label='right', closed='right' 表示 12:00-13:00 的平均值标记为 13:00 (根据具体业务调整，通常取整点)
    # 这里使用最通用的 resample 方式，并保留与 EC 重叠的部分
    
    # 注意：resample 需要一个 freq string (如 '1H')，如果 ec_freq 是 Timedelta，需要转换
    # 简单起见，我们使用 reindex + interpolate 或者 merge_asof，但为了聚合效果，resample 最好
    
    # 简便方法：先 resample 到 EC 频率，再 reindex
    df_resampled = df.resample(ec_freq).mean()
    
    print(f"降采样后功率数据条数: {len(df_resampled)}")
    
    return df_resampled[[TARGET_COL_NAME]]

def merge_and_filter(df_ec, df_power):
    print("\n开始数据对齐 (以 EC 时间戳为基准)...")
    
    # 使用 Inner Join，只保留两者都有的时间段 (作为训练集，必须有 Label)
    df_merged = pd.merge(df_ec, df_power, left_index=True, right_index=True, how='inner')
    
    print(f"最终对齐后数据形状: {df_merged.shape}")
    
    if df_merged.empty:
        raise ValueError("错误: 对齐后数据为空！请检查两个文件的时间段是否有重叠，或时间时区是否一致。")
        
    # 缺失值处理 (Resample 可能产生 NaN)
    df_merged = df_merged.interpolate(method='linear', limit_direction='both')
    df_merged = df_merged.fillna(method='bfill').fillna(method='ffill')
    
    # 特征筛选
    numeric_df = df_merged.select_dtypes(include=[np.number])
    correlations = numeric_df.corrwith(numeric_df[TARGET_COL_NAME]).abs()
    feature_corrs = correlations.drop(TARGET_COL_NAME, errors='ignore')
    
    print(f"\n特征相关性 Top {TOP_N_FEATURES}:")
    print(feature_corrs.nlargest(10))
    
    selected_features = feature_corrs.nlargest(TOP_N_FEATURES).index.tolist()
    
    # 物理增强
    if ENABLE_PHYSICS_AUGMENTATION:
        for feat in PHYSICS_FEATURES:
            if feat in df_merged.columns and feat not in selected_features:
                selected_features.append(feat)
                
    selected_features = list(set(selected_features))
    selected_features.sort()
    
    print(f"最终特征: {selected_features}")
    
    output_cols = selected_features + [TARGET_COL_NAME]
    df_final = df_merged[output_cols].copy()
    
    df_final.rename(columns={TARGET_COL_NAME: 'OT'}, inplace=True)
    df_final = df_final.reset_index()
    df_final.rename(columns={'index': 'date'}, inplace=True)
    
    return df_final

def save_result(df):
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    df.to_csv(save_path, index=False)
    print(f"\n文件保存成功: {save_path}")

def main():
    if not os.path.exists(FORECAST_FILE) or not os.path.exists(POWER_FILE):
        print("错误：输入文件不存在。")
        return

    try:
        # 1. 加载 EC (主时间轴)
        df_ec = load_ec_forecast(FORECAST_FILE)
        
        # 2. 加载并降采样 Power
        df_power = load_and_resample_power(POWER_FILE, df_ec.index)
        
        # 3. 合并与筛选
        df_final = merge_and_filter(df_ec, df_power)
        
        # 4. 保存
        save_result(df_final)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n处理失败: {e}")

if __name__ == "__main__":
    main()