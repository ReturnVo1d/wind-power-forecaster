import torch
import pandas as pd
import numpy as np
import json
import os
import argparse
import pickle
import sys
from datetime import datetime, timedelta

from torchtsmixer import TSMixerExt
from utils import StandardScaler


IGNORED_TIME_COLS = {'date', 'Date', 'Report_Time', 'Forecast_Time', '起报时间', '预测时间'}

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
}

# 输出文件要求的列名对应的内部列名
OUTPUT_MAPPING = {
    'WINDSPEED': 'WindSpeed_100m',
    'WINDDIRECTION': 'WindDirection_100m',
    'TEMPERATURE': 'Temperature_2m',
    'PRESSURE': 'Pressure_Surface',
    'HUMIDITY': 'Humidity_10m'
}

def get_cmd_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Forecast Deployment Script")
    
    # 路径参数
    parser.add_argument('--checkpoint_root', type=str, default='checkpoints/655600', 
                        help='模型检查点根目录')
    parser.add_argument('--dataset_root', type=str, default='datasets', 
                        help='数据集根目录')
    parser.add_argument('--deploy_output_root', type=str, default='checkpoints/655600/deploy_results', 
                        help='预测结果输出目录')
    
    # 其他参数
    parser.add_argument('--day', type=int, default=0, 
                        help='时间偏移量。')
    
    return parser.parse_args()

def load_model_and_scaler(checkpoint_dir, device):
    """加载配置、模型权重和Scaler"""
    config_path = os.path.join(checkpoint_dir, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, 'r') as f:
        # 这里加载的是模型训练时的配置 (hidden_dim等)，不要与外层的 cmd_args 混淆
        args = argparse.Namespace(**json.load(f))
    
    scaler_path = os.path.join(checkpoint_dir, "scaler.pkl")
    scaler = None
    if os.path.exists(scaler_path):
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
    else:
        print("Warning: Scaler not found! Running without normalization (Not Recommended).")

    model = TSMixerExt(
        sequence_length=args.seq_len,
        prediction_length=args.pred_len,
        input_channels=args.input_channels,
        extra_channels=args.extra_channels,
        static_channels=args.static_channels,
        output_channels=1,
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        dropout_rate=args.dropout,
        normalize_before=args.normalize_before,
        norm_type=args.norm_type,
        activation_fn="relu"
    ).to(device)

    weight_path = os.path.join(checkpoint_dir, "best_model.pth")
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()
    
    return model, scaler, args

def forecast(day: int, cmd_args):
    """
    Args:
        day (int): 时间偏移量。
        cmd_args: 命令行参数对象，包含路径配置。
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. 计算日期
    report_date_obj = datetime.now() - timedelta(days=day)
    date_str = report_date_obj.strftime('%Y%m%d')
    
    # 2. 定位模型目录 (使用 args 传入的路径)
    model_dir = cmd_args.checkpoint_root 
    if not os.path.exists(model_dir):
        print(f"Error: Model dir not found: {model_dir}")
        return

    # 加载模型
    model, scaler, args = load_model_and_scaler(model_dir, device)
    
    # 获取 Station ID
    if hasattr(args, 'dataset_id'):
        station_id = str(args.dataset_id)
    else:
        try:
            # 尝试从模型配置中的 data_path 提取，或者你可以根据需要修改这里的逻辑
            station_id = args.data_path.split('/')[-2]
        except:
            print("Error: Could not extract station_id from config.")
            return

    # 3. 寻找输入文件 (使用 args 传入的路径)
    base_input_path = os.path.join(cmd_args.dataset_root, station_id)
    input_filename = f"{station_id}_{date_str}.csv"
    input_csv_path = os.path.join(base_input_path, input_filename)
    
    if not os.path.exists(input_csv_path):
        print(f"Error: Input forecast file not found: {input_csv_path}")
        return
        
    print(f"[{station_id}] Processing date: {date_str}")
    print(f"Input: {input_csv_path}")

    # 4. 读取与清洗数据
    df_raw = pd.read_csv(input_csv_path)
    df_raw.rename(columns=FORECAST_COL_MAP, inplace=True)
    
    # 确保有一个用于索引的时间列，但不作为特征输入
    time_col_name = 'Forecast_Time'
    if time_col_name not in df_raw.columns:
        if len(df_raw.columns) > 0:
            df_raw[time_col_name] = df_raw.iloc[:, 0]
        else:
            print("Error: Empty dataframe.")
            return

    # 补全逻辑：风速计算
    if 'WindSpeed_100m' not in df_raw.columns:
        if 'Wind_U_100m' in df_raw.columns and 'Wind_V_100m' in df_raw.columns:
            print("Info: Calculating WindSpeed_100m from U/V components.")
            df_raw['WindSpeed_100m'] = np.sqrt(df_raw['Wind_U_100m']**2 + df_raw['Wind_V_100m']**2)
        else:
            print("Warning: WindSpeed_100m missing. Using 0.")
            df_raw['WindSpeed_100m'] = 0

    # 5. 基于columns.txt的特征对齐
    col_def_path = os.path.join(model_dir, "column_names.txt")
    if not os.path.exists(col_def_path):
        col_def_path = os.path.join(model_dir, "columns.txt")
        if not os.path.exists(col_def_path):
            print("Error: column_names.txt / columns.txt missing.")
            return
    
    with open(col_def_path, 'r', encoding='utf-8') as f:
        train_cols = [line.strip() for line in f.readlines() if line.strip()]
    
    target_col = train_cols[-1] # OT列 
    
    # 剔除 OT 和 所有时间列
    feature_cols = [
        c for c in train_cols 
        if c != target_col and c not in IGNORED_TIME_COLS
    ]
    
    missing = [c for c in feature_cols if c not in df_raw.columns]
    if missing:
        print(f"Error: Missing exogenous features in input: {missing}")
        return

    # 6. 构建进入 Scaler 的数据矩阵
    # [Feature_1, ..., Feature_N, Dummy_OT]
    df_for_model = df_raw[feature_cols].copy()
    
    # 伪造OT列避免 Scaler 报错
    df_for_model[target_col] = 0.0 
    
    try:
        raw_values_aligned = df_for_model.values.astype(float)
    except ValueError as e:
        print(f"Error: Data conversion failed. Contains non-numeric values: {e}")
        return

    # 7. 归一化
    if scaler:
        try:
            norm_values = scaler.transform(raw_values_aligned)
        except ValueError as ve:
            print(f"Scaler Error: Dimension mismatch. Check columns.")
            return
    else:
        norm_values = raw_values_aligned

    # 8. 构造 Tensor
    if len(norm_values) < args.pred_len:
        print(f"Error: Input length ({len(norm_values)}) < Pred Len ({args.pred_len})")
        return

    norm_fut = norm_values[:args.pred_len, :]

    # x_hist 直接全 0 (归一化意义下的 Mean)
    x_hist = torch.zeros((1, args.seq_len, args.input_channels)).float().to(device)
    
    # x_ex_hist: [1, seq_len, extra]
    first_step_features = torch.tensor(norm_fut[0, :-1]).float().to(device)
    x_ex_hist = first_step_features.unsqueeze(0).repeat(args.seq_len, 1).unsqueeze(0)
    
    # x_ex_fut: [1, pred_len, extra]
    x_ex_fut = torch.tensor(norm_fut[:, :-1]).unsqueeze(0).float().to(device)
    
    # x_stat
    x_stat = torch.zeros((1, args.static_channels)).float().to(device)

    # 9. 推理
    with torch.no_grad():
        preds = model(x_hist, x_ex_hist, x_ex_fut, x_stat)
        preds_np = preds.cpu().numpy().reshape(-1)

    # 10. 反归一化
    if scaler:
        final_preds = scaler.inverse_transform_column(preds_np.reshape(-1, 1), -1).flatten()
    else:
        final_preds = preds_np
    
    # 物理约束
    final_preds[final_preds < 0] = 0
    capacity_limit = getattr(args, 'capacity', None)
    if capacity_limit is not None and capacity_limit > 0:
        final_preds[final_preds > capacity_limit] = capacity_limit

    # =========================================================
    # 11. 结果生成与插值 (6h -> 15min)
    # =========================================================
    
    output_df = df_raw.iloc[:args.pred_len].copy()
    output_df['ACTIVEPOWER'] = final_preds
    
    output_df[time_col_name] = pd.to_datetime(output_df[time_col_name])
    output_df.set_index(time_col_name, inplace=True)
    
    export_df = pd.DataFrame(index=output_df.index)
    
    final_output_cols = ['WINDSPEED', 'WINDDIRECTION', 'TEMPERATURE', 'PRESSURE', 'HUMIDITY', 'ACTIVEPOWER']
    
    for out_col in final_output_cols:
        if out_col == 'ACTIVEPOWER':
            export_df[out_col] = output_df['ACTIVEPOWER']
        else:
            internal_col = OUTPUT_MAPPING.get(out_col)
            if internal_col and internal_col in output_df.columns:
                export_df[out_col] = output_df[internal_col]
            else:
                export_df[out_col] = 0.0
    
    # 插值
    df_15min = export_df.resample('15T').interpolate(method='linear')
    
    df_15min['P10'] = df_15min['ACTIVEPOWER'] * 0.8
    df_15min['P90'] = df_15min['ACTIVEPOWER'] * 1.2
    
    df_15min.reset_index(inplace=True)
    df_15min.rename(columns={df_15min.columns[0]: 'DATETIME'}, inplace=True)
    
    def format_row(row):
        dt_str = row['DATETIME'].strftime('%Y%m%d%H%M')
        vals = [
            f"{row['WINDSPEED']:.2f}",
            f"{row['WINDDIRECTION']:.2f}",
            f"{row['TEMPERATURE']:.2f}",
            f"{row['PRESSURE']:.2f}",
            f"{row['HUMIDITY']:.2f}",
            f"{row['ACTIVEPOWER']:.2f}",
            f"{row['P10']:.2f}",
            f"{row['P90']:.2f}"
        ]
        return dt_str + "\t" + "\t".join(vals)

    # 12. 写入文件 (使用 args 传入的 output 路径)
    out_dir = os.path.join(cmd_args.deploy_output_root, station_id)
    os.makedirs(out_dir, exist_ok=True)
    
    output_filename = f"{date_str}_{station_id}.txt"
    output_full_path = os.path.join(out_dir, output_filename)
    
    header = "DATETIME\tWINDSPEED\tWINDDIRECTION\tTEMPERATURE\tPRESSURE\tHUMIDITY\tACTIVEPOWER\tP10\tP90"
    
    with open(output_full_path, 'w', encoding='utf-8') as f:
        f.write(header + "\n")
        for _, row in df_15min.iterrows():
            line = format_row(row)
            f.write(line + "\n")
            
    print(f"Success! Generated file: {output_full_path}")

if __name__ == "__main__":
    # 解析命令行参数
    cmd_args = get_cmd_args()
    forecast(207, cmd_args)