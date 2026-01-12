#生成训练数据集
import argparse
import os
import numpy as np
import pandas as pd
import warnings

# 忽略插值可能产生的无关警告
warnings.filterwarnings('ignore')

# 1. 获取当前脚本所在的绝对目录 (.../dataset_generation)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. 获取项目根目录 (即 SCRIPT_DIR 的上一级 .../TSmixer)
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
parser = argparse.ArgumentParser()
parser.add_argument('--dataset_id', type=str,default='1301110503')
parser.add_argument('--root_dir', type=str,default='datasets/1301110503')
args = parser.parse_args()
DATASET_ID = args.dataset_id
ROOT_DIR = args.root_dir
# DATASET_ID = '1301110503'
# 3. 拼接路径 (根据截图修正了文件名)
# 气象数据路径
FORECAST_FILE = os.path.join(
    PROJECT_ROOT, 
    ROOT_DIR, 
    DATASET_ID+'_ec_history_weather.csv'
)

POWER_FILE = os.path.join(
    PROJECT_ROOT, 
    ROOT_DIR, 
    DATASET_ID+'_realPower.csv'
)

# 输出目录
OUTPUT_DIR = os.path.join(PROJECT_ROOT, ROOT_DIR)
OUTPUT_FILENAME = DATASET_ID+'.csv'

# 打印路径检查 (调试用)
print(f"脚本位置: {SCRIPT_DIR}")
print(f"气象文件: {FORECAST_FILE}")
print(f"功率文件: {POWER_FILE}")

#列名映射
FORECAST_COL_MAP = {
    # 时间相关
    '起报时间': 'Report_Time',
    '预测时间': 'Forecast_Time',
    
    '100m u方向风速（m s**-1）': 'Wind_U_100m',
    '100m v方向风速（m s**-1）': 'Wind_V_100m',
    '100m风速（m s**-1）': 'WindSpeed_100m',
    '100m风向（°）': 'WindDirection_100m',
    

    '2m温度（K）': 'Temperature_2m',
    '地表气压（Pa）': 'Pressure_Surface',
    '海平面气压（Pa）': 'Pressure_SeaLevel',
    '2m露点温度（K）': 'DewPoint_2m',
    '10m湿度（%rh）': 'Humidity_10m',
    

    '地表太阳辐射（J m**-2）': 'Solar_Radiation',
    '云量（0 - 1）': 'Cloud_Cover',
    '能见度（m）': 'Visibility',
    

    '10m u方向风速（m s**-1）': 'Wind_U_10m',
    '10m v方向风速（m s**-1）': 'Wind_V_10m',
    '10m风速（m s**-1）': 'WindSpeed_10m',
    '10m风向（°）': 'WindDirection_10m',
    '200m风速（m s**-1）': 'WindSpeed_200m',
    '200m风向（°）': 'WindDirection_200m'
}

# 功率文件列名配置
POWER_TIME_COL = 'dtime'      # 时间列名
POWER_VAL_COL = 'instant'     # 功率列名 (OT)
TARGET_COL_NAME = 'Actual_Power' 


TIME_FORMAT = '%Y-%m-%d %H:%M:%S'

# --- 特征筛选配置 ---
MISSING_THRESHOLD = 0.10     
TOP_N_FEATURES = 2  #保留相关性topN的特征      
ENABLE_PHYSICS_AUGMENTATION = True #强制保留开关

# 强制保留的物理特征
PHYSICS_FEATURES = [
    'WindSpeed_100m', 
    'Wind_U_100m', 
    'Wind_V_100m',
    # 'WindDirection_100m',
    'Temperature_2m', 
    'Pressure_Surface'
]

# 不允许插值的关键列
CRITICAL_UV_COLS = ['Wind_U_100m', 'Wind_V_100m']


def calculate_wind_from_uv(df):
    """
    尝试补全：如果有UV但没速向，算速向；如果有速向没UV，算UV。
    """
    u_col = 'Wind_U_100m'
    v_col = 'Wind_V_100m'
    spd_col = 'WindSpeed_100m'
    dir_col = 'WindDirection_100m'
    
    # 确保列存在
    cols = df.columns
    if u_col not in cols or v_col not in cols:
        return df

    # 1. 有UV，补全 Speed/Dir
    # 补全 Speed
    if spd_col in cols:
        mask = df[spd_col].isna() & df[u_col].notna() & df[v_col].notna()
        if mask.any():
            df.loc[mask, spd_col] = np.sqrt(df.loc[mask, u_col]**2 + df.loc[mask, v_col]**2)
    
    # 补全 Dir
    if dir_col in cols:
        mask = df[dir_col].isna() & df[u_col].notna() & df[v_col].notna()
        if mask.any():
            u = df.loc[mask, u_col]
            v = df.loc[mask, v_col]
            deg = np.degrees(np.arctan2(v, u))
            df.loc[mask, dir_col] = (270 - deg) % 360
                
    # 2. 有Speed/Dir，补全 UV (防止UV全空被丢弃)
    if spd_col in cols and dir_col in cols:
        mask_uv = (df[u_col].isna() | df[v_col].isna()) & df[spd_col].notna() & df[dir_col].notna()
        if mask_uv.any():
            wd_rad = np.radians((270 - df.loc[mask_uv, dir_col]) % 360)
            ws = df.loc[mask_uv, spd_col]
            df.loc[mask_uv, u_col] = ws * np.cos(wd_rad)
            df.loc[mask_uv, v_col] = ws * np.sin(wd_rad)
            
    return df

def load_and_process_forecast(file_path):
    print(f"正在读取气象数据: {file_path}")
    # 尝试读取
    try:
        df = pd.read_csv(file_path, encoding='GBK')
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(file_path, encoding='UTF-8')
        except:
            # 最后的尝试，忽略错误字符
            df = pd.read_csv(file_path, encoding='GBK', errors='ignore')

    # 清除列名空格
    df.columns = df.columns.str.strip()

    # 映射列名
    df = df.rename(columns=FORECAST_COL_MAP)
    
    # 时间解析
    df['Report_Time'] = pd.to_datetime(df['Report_Time'], errors='coerce')
    df['Forecast_Time'] = pd.to_datetime(df['Forecast_Time'], errors='coerce')
    df.dropna(subset=['Report_Time', 'Forecast_Time'], inplace=True)
    
    # 补全
    df = calculate_wind_from_uv(df)
    
    # 保留最新预报
    df = df.sort_values(by=['Forecast_Time', 'Report_Time'], ascending=[True, False])
    df = df.drop_duplicates(subset=['Forecast_Time'], keep='first')
    df = df.set_index('Forecast_Time').sort_index()
    
    # 只保留映射后的有效列
    valid_cols = [c for c in FORECAST_COL_MAP.values() if c in df.columns and c not in ['Report_Time', 'Forecast_Time']]
    return df[valid_cols]

def load_power_data(file_path):
    print(f"正在读取功率数据: {file_path}")
    try:
        df = pd.read_csv(file_path, encoding='GB2312')
    except:
        df = pd.read_csv(file_path, encoding='utf-8-sig')

    # 清除列名空格
    df.columns = df.columns.str.strip()

    # 检查时间列
    if POWER_TIME_COL not in df.columns:
        print("\n" + "!"*50)
        print(f"错误: 在功率文件中找不到时间列 '{POWER_TIME_COL}'")
        print(f"[调试信息] 实际列名: {df.columns.tolist()}")
        print("!"*50 + "\n")
        raise KeyError(f"Missing configured time column: {POWER_TIME_COL}")

    # 重命名
    df.rename(columns={POWER_TIME_COL: 'date'}, inplace=True)
    
    if POWER_VAL_COL in df.columns:
        df.rename(columns={POWER_VAL_COL: TARGET_COL_NAME}, inplace=True)
    else:
        print(f"警告: 未找到功率列 '{POWER_VAL_COL}'，实际列名: {df.columns.tolist()}")
        # 如果找不到 instant，尝试寻找包含 'power' 或 'active' 的列作为备选
        possible_cols = [c for c in df.columns if 'power' in c.lower() or 'active' in c.lower() or 'instant' in c.lower()]
        if possible_cols:
            print(f"-> 尝试使用推断列: {possible_cols[0]}")
            df.rename(columns={possible_cols[0]: TARGET_COL_NAME}, inplace=True)

    df['date'] = pd.to_datetime(df['date'], format=TIME_FORMAT, errors='coerce')
    df.dropna(subset=['date', TARGET_COL_NAME], inplace=True)
    df = df.set_index('date').sort_index()
    return df[[TARGET_COL_NAME]]

def preprocess_and_merge(df_forecast, df_power):
    print("\n开始数据对齐...")
    
    # 1. 数据对齐 (Left Join 以功率数据时间为准)
    df_merged = pd.merge(df_power, df_forecast, left_index=True, right_index=True, how='left')
    print(f"对齐后初始形状: {df_merged.shape}")
    
    # 2.1 检查 UV 列 
    existing_uv_cols = [c for c in CRITICAL_UV_COLS if c in df_merged.columns]
    
    if len(existing_uv_cols) > 0:
        before_drop = len(df_merged)
        df_merged.dropna(subset=existing_uv_cols, inplace=True)
        after_drop = len(df_merged)
        print(f"因缺失关键风速数据，剔除了 {before_drop - after_drop} 行。")
    
    if df_merged.empty:
        raise ValueError("错误：清洗后数据为空。")

    # 2.2 插值补全
    # 功率裁剪负值
    if TARGET_COL_NAME in df_merged.columns:
        df_merged[TARGET_COL_NAME] = df_merged[TARGET_COL_NAME].clip(lower=0)
    
    # 线性插值
    df_merged = df_merged.interpolate(method='linear', limit_direction='both')
    df_merged = df_merged.fillna(method='bfill').fillna(method='ffill')
    
    # 3. 特征筛选
    # 移除空列
    df_merged.dropna(axis=1, how='all', inplace=True)
    
    numeric_df = df_merged.select_dtypes(include=[np.number])
    correlations = numeric_df.corrwith(numeric_df[TARGET_COL_NAME]).abs()
    feature_corrs = correlations.drop(TARGET_COL_NAME, errors='ignore')
    
    print(f"\n特征与功率的相关性 (Top {TOP_N_FEATURES}):")
    print(feature_corrs.nlargest(10))
    
    # 自动选 Top N
    selected_features = feature_corrs.nlargest(TOP_N_FEATURES).index.tolist()
    
    # 物理强制增强
    if ENABLE_PHYSICS_AUGMENTATION:
        for feat in PHYSICS_FEATURES:
            if feat in df_merged.columns and feat not in selected_features:
                selected_features.append(feat)
    
    selected_features = list(set(selected_features))
    
    # 确保列顺序稳定: [Date, Feat1, Feat2, ..., OT]
    # 先把特征按名称排序，保证每次运行列顺序一致
    selected_features.sort()
    
    final_features = [f for f in selected_features if f in df_merged.columns]
    
    print(f"\n最终选定的外生变量 ({len(final_features)}个): {final_features}")
    
    output_cols = final_features + [TARGET_COL_NAME]
    final_df = df_merged[output_cols].copy()
    
    final_df.rename(columns={TARGET_COL_NAME: 'OT'}, inplace=True)
    final_df = final_df.reset_index() 
    
    return final_df

def save_result(df):
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
    save_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    df.to_csv(save_path, index=False)
    
    print("\n" + "="*40)
    print(f"处理完成！文件已保存至: {save_path}")
    print("="*40)
    print(f"最终数据形状: {df.shape}")
    print(f"列结构: {df.columns.tolist()}")
    print("-" * 40)
    print(df.head(3).to_markdown(index=False))

def main():
    if not os.path.exists(FORECAST_FILE) or not os.path.exists(POWER_FILE):
        print("错误：输入文件不存在，请检查路径。")
        print(f"Forecast: {FORECAST_FILE}")
        print(f"Power: {POWER_FILE}")
        return

    try:
        df_forecast = load_and_process_forecast(FORECAST_FILE)
        df_power = load_power_data(POWER_FILE)
        
        df_final = preprocess_and_merge(df_forecast, df_power)
        save_result(df_final)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n处理失败: {e}")

if __name__ == "__main__":
    main()