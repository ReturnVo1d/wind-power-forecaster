'''
生成测试使用的数据，输出多个csv文件，每个包含185时间步的数据，模拟实际预测时的数据模式。
'''
import argparse
import os
import pandas as pd
import numpy as np
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')

# ================= 配置区域 =================
parser = argparse.ArgumentParser()
parser.add_argument('--dataset_id', type=str,default='1301110503')
parser.add_argument('--root_dir', type=str,default='datasets/1301110503')
args = parser.parse_args()
DATASET_ID = args.dataset_id
ROOT_DIR = args.root_dir

# 1. 动态生成文件路径
RAW_FORECAST_FILE = os.path.join(ROOT_DIR, f'{DATASET_ID}_ec_history_weather.csv')
RAW_POWER_FILE    = os.path.join(ROOT_DIR, f'{DATASET_ID}_realPower.csv')
TRAIN_DATA_PATH   = os.path.join(ROOT_DIR, f'{DATASET_ID}.csv')
OUTPUT_PARENT_DIR = os.path.join(ROOT_DIR, 'forecast')
LOG_FILE_PATH     = os.path.join(ROOT_DIR, 'generation_error_log.txt')

# 2. 筛选参数
PREDICT_DAYS = 46      # 需要生成多少天的数据
INTERPOLATE_LIMIT = 2  # 零星插值限制：连续缺失超过2个点(12小时)视为无效
TRAIN_RATIO = 0.8      # 训练集占比，用于确定 Test 开始时间

# 3. 列名定义

# [功率数据列名映射]
# 时间列名 -> 'date'
# 功率值列名 ->  'OT'
POWER_COL_MAP = { 
    'time_col_raw': 'dtime',   
    'power_col_raw': 'instant' # 根据实际csv修改
}

# 列名映射
FORECAST_COL_MAP = {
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
# -----------------------------------------------------------

# ============================================

def get_test_start_timestamp(train_file_path, ratio=0.8):
    """读取原始数据集，计算 Test 集的起始时间"""
    if not os.path.exists(train_file_path):
        raise FileNotFoundError(f"找不到参考训练集: {train_file_path}")
    
    print(f"正在分析训练集时间分割点: {train_file_path}")
    df = pd.read_csv(train_file_path)
    # 假设第一列是 date
    date_col = df.columns[0] 
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    
    split_idx = int(len(df) * ratio)
    split_date = df.iloc[split_idx][date_col]
    print(f" -> 数据总行数: {len(df)}")
    print(f" -> 分割索引: {split_idx}")
    print(f" -> Test集起始时间: {split_date}")
    return split_date

def calculate_wind_from_uv(df):
    """UV风速转合成风速风向"""
    u_col = 'Wind_U_100m'
    v_col = 'Wind_V_100m'
    spd_col = 'WindSpeed_100m'
    dir_col = 'WindDirection_100m'
    cols = df.columns
    if u_col not in cols or v_col not in cols: return df
    
    # 补全风速
    if spd_col in cols:
        mask = df[spd_col].isna() & df[u_col].notna() & df[v_col].notna()
        df.loc[mask, spd_col] = np.sqrt(df.loc[mask, u_col]**2 + df.loc[mask, v_col]**2)
    
    # 补全风向
    if dir_col in cols:
        mask = df[dir_col].isna() & df[u_col].notna() & df[v_col].notna()
        if mask.any():
            deg = np.degrees(np.arctan2(df.loc[mask, v_col], df.loc[mask, u_col]))
            df.loc[mask, dir_col] = (270 - deg) % 360
    return df

def main():
    if not os.path.exists(OUTPUT_PARENT_DIR): os.makedirs(OUTPUT_PARENT_DIR)
    
    log_f = open(LOG_FILE_PATH, 'w', encoding='utf-8-sig')
    def log(msg):
        log_f.write(msg + "\n")

    # 1. 获取目标列结构 (Schema)
    df_ref = pd.read_csv(TRAIN_DATA_PATH, nrows=5)
    target_columns = df_ref.columns.tolist() 

    # 2. 确定 Test 集起始时间
    TEST_START_DATE = get_test_start_timestamp(TRAIN_DATA_PATH, TRAIN_RATIO)

    # 3. 读取并处理 功率数据
    print("读取功率数据...")
    try: df_power = pd.read_csv(RAW_POWER_FILE, encoding='GB2312')
    except: df_power = pd.read_csv(RAW_POWER_FILE, encoding='utf-8-sig')
    
    # [修改点] 使用配置好的 POWER_COL_MAP 进行重命名
    df_power.columns = df_power.columns.str.strip()
    rename_dict = {
        POWER_COL_MAP['time_col_raw']: 'date', 
        POWER_COL_MAP['power_col_raw']: 'OT'
    }
    df_power = df_power.rename(columns=rename_dict)
    
    # 确保转换成功
    if 'date' not in df_power.columns or 'OT' not in df_power.columns:
        raise KeyError(f"功率文件列名匹配失败！请检查 POWER_COL_MAP 配置。\n实际列名: {df_power.columns.tolist()}")

    df_power['date'] = pd.to_datetime(df_power['date'])
    
    # 去重、排序、设索引
    df_power = df_power.drop_duplicates('date').set_index('date').sort_index()
    # 只保留 OT 列，方便 Join
    df_power = df_power[['OT']]
    
    POWER_MAX_DATE = df_power.index.max()
    log(f"功率数据范围: {df_power.index.min()} ~ {POWER_MAX_DATE}")

    # 4. 读取并处理 气象预报数据
    print("读取气象预报数据...")
    try: df_weather = pd.read_csv(RAW_FORECAST_FILE, encoding='GBK')
    except: df_weather = pd.read_csv(RAW_FORECAST_FILE, encoding='UTF-8-sig')
    
    df_weather.columns = df_weather.columns.str.strip()
    df_weather = df_weather.rename(columns=FORECAST_COL_MAP)
    df_weather['Report_Time'] = pd.to_datetime(df_weather['Report_Time'], errors='coerce')
    df_weather['Forecast_Time'] = pd.to_datetime(df_weather['Forecast_Time'], errors='coerce')
    df_weather.dropna(subset=['Report_Time', 'Forecast_Time'], inplace=True)
    df_weather = calculate_wind_from_uv(df_weather)

    # 5. 开始遍历处理
    report_times = sorted(df_weather['Report_Time'].unique())
    print(f"开始生成 Test 集数据... 总起报数: {len(report_times)}")
    
    valid_count = 0
    
    for rt in tqdm(report_times):
        rt_ts = pd.to_datetime(rt)
        
        # --- 筛选策略 1: 只取 Test 集 ---
        if rt_ts < TEST_START_DATE:
            continue
        
        header_log = f"起报日期: {rt_ts}"
        
        # 提取当前起报的所有预报行
        df_sub = df_weather[df_weather['Report_Time'] == rt].copy()
        
        # 截取未来 N 天的数据
        end_time_ideal = rt_ts + pd.Timedelta(days=PREDICT_DAYS)
        mask_time = (df_sub['Forecast_Time'] >= rt_ts) & (df_sub['Forecast_Time'] <= end_time_ideal)
        df_sub = df_sub[mask_time].sort_values('Forecast_Time')
        
        if df_sub.empty:
            log(f"{header_log} -> 跳过 (无对应预报数据)")
            continue

        # --- 筛选策略 2: 严格对齐 (Merge) ---
        df_sub = df_sub.set_index('Forecast_Time')
        
        # 构造结果容器
        weather_cols_needed = [c for c in target_columns if c not in ['date', 'OT']]
        
        available_cols = [c for c in weather_cols_needed if c in df_sub.columns]
        if len(available_cols) != len(weather_cols_needed):
            log(f"{header_log} -> 跳过 (气象特征缺失)")
            continue
            
        df_merged = df_sub[available_cols].copy()
        df_merged.index.name = 'date' 
        
        # Join 功率数据
        df_merged = df_merged.join(df_power, how='left')
        
        # --- 筛选策略 3: 零星插值 ---
        df_merged['OT'] = df_merged['OT'].interpolate(method='linear', limit=INTERPOLATE_LIMIT, limit_direction='both')
        
        # --- 完整性检查 ---
        df_merged = df_merged.reset_index()
        
        if df_merged[target_columns].isnull().any().any():
            log(f"{header_log} -> 跳过 (插值后仍存在缺失，数据不连续)")
            continue
            
        min_rows = (PREDICT_DAYS * 24) // 6 * 0.9 
        if len(df_merged) < min_rows:
            log(f"{header_log} -> 跳过 (长度不足: {len(df_merged)})")
            continue

        # --- 保存 ---
        df_out = df_merged[target_columns]
        
        file_name = str(rt).replace(':', '').replace('-', '').replace(' ', '_')[:8] + ".csv"
        save_path = os.path.join(OUTPUT_PARENT_DIR, file_name)
        
        df_out.to_csv(save_path, index=False)
        valid_count += 1
        log(f"{header_log} -> 成功 ({len(df_out)}行)")

    log_f.close()
    print(f"\n处理完成。")
    print(f"Test集起始时间: {TEST_START_DATE}")
    print(f"成功生成 Test 集样本数: {valid_count}")
    print(f"日志路径: {LOG_FILE_PATH}")

if __name__ == '__main__':
    main()