#输出测试集的整个完整的预测序列并计算正确率
import torch
from torch.utils.data import DataLoader
from torchtsmixer import TSMixerExt
import pandas as pd
import numpy as np
import pickle
import os
import json
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from datetime import datetime
import sys
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)
from utils import Logger, StandardScaler
from dataset import WindPowerDataset

def get_args():
    parser = argparse.ArgumentParser(description='TSMixer Prediction with High-Res Energy Calculation')
    
    # 基础配置
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints/long_soda', help='检查点文件夹路径')
    parser.add_argument('--data_path', type=str, default='datasets/1301110503/1301110503.csv', help='(已失效，自动从ckpt推断) 模型输入的对齐数据路径')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    # 真实电量计算配置
    parser.add_argument('--use_raw_power', default=False,action='store_true', help='开关：是否利用高频数据修正总电量数值')
    parser.add_argument('--raw_power_path', type=str, default='datasets/1301110503/1301110503_realPower.csv', 
                        help='原始高频功率数据路径')
    
    return parser.parse_args()

def calculate_energy(power_array, timestamps):
    """
    电量计算
    """
    ts = pd.to_datetime(timestamps)
    ts_seconds = ts.view('int64') // 10**9
    delta_seconds = np.diff(ts_seconds)
    delta_hours = delta_seconds / 3600.0
    
    # 补齐最后一个点
    if len(delta_hours) > 0:
        last_step = delta_hours[-1]
    else:
        last_step = 1.0 # 默认1h
    
    delta_hours = np.append(delta_hours, last_step)
    
    # 计算
    step_energy = power_array * delta_hours
    cum_energy = np.cumsum(step_energy)
    
    return step_energy, cum_energy, delta_hours

def load_raw_total_energy(raw_path, start_time, end_time, logger):
    """
    仅计算高频数据的总电量，不返回时间序列以避免绘图对齐问题
    """
    logger.info(f"Loading RAW high-frequency power data for TOTAL ENERGY calculation only...")
    try:
        try:
            df = pd.read_csv(raw_path, encoding='GB2312')
        except:
            df = pd.read_csv(raw_path, encoding='GBK')
            
        df.columns = df.columns.str.strip()
        
        if 'dtime' not in df.columns or 'instant' not in df.columns:
            logger.info(f"Error: Raw CSV missing required columns.")
            return None

        df['dtime'] = pd.to_datetime(df['dtime'])
        
        # 筛选时间范围
        mask = (df['dtime'] >= pd.to_datetime(start_time)) & (df['dtime'] <= pd.to_datetime(end_time))
        df_subset = df.loc[mask].sort_values('dtime').copy()
        
        if df_subset.empty:
            logger.info("Warning: No raw data found in range!")
            return None
            
        df_subset['instant'] = df_subset['instant'].clip(lower=0)
        
        raw_power = df_subset['instant'].values
        raw_times = df_subset['dtime'].values
        
        # 计算高频下的总电量
        _, cum_energy, _ = calculate_energy(raw_power, raw_times)
        
        total_raw_energy = cum_energy[-1]
        logger.info(f"Raw High-Res Total Energy Calculated: {total_raw_energy/1000:.2f} MWh ({len(df_subset)} points)")
        
        return total_raw_energy

    except Exception as e:
        logger.info(f"Failed to load raw power data: {e}")
        return None

def predict_sequential():
    args_p = get_args()
    device = args_p.device
    
    # 1. 加载配置 (获取训练时的 args，包含 capacity 和 data_path)
    config_path = os.path.join(args_p.checkpoint_dir, "config.json")
    with open(config_path, 'r') as f:
        train_args_dict = json.load(f)
        args = argparse.Namespace(**train_args_dict)
    
    run_dir = args_p.checkpoint_dir
    log_path = os.path.join(run_dir, "energy_predict_final.log")
    logger = Logger(log_path)
    
    # [核心修改] 自动推断 station_id 和 data_path
    train_data_path_orig = getattr(args, 'data_path', '')
    if train_data_path_orig:
        # 提取文件名作为 station_id (例如 datasets/.../1301110503.csv -> 1301110503)
        station_id = os.path.splitext(os.path.basename(train_data_path_orig))[0]
        # 自动构建路径
        auto_data_path = f"datasets/{station_id}/{station_id}.csv"
        # 覆盖 args_p 中的路径
        args_p.data_path = auto_data_path
        logger.info(f"Auto-detected Station ID: {station_id}")
        logger.info(f"Auto-set Data Path: {args_p.data_path}")
    else:
        # 兜底逻辑
        logger.info("Warning: Could not find 'data_path' in checkpoint config. Using command line argument.")
        station_id = "prediction_results" # 默认名
    # =================================================================

    logger.info(f"Starting Prediction. Raw Power Mode: {args_p.use_raw_power}")
    logger.info(f"Using Training Capacity: {args.capacity}")

    # 2. 数据准备
    df = pd.read_csv(args_p.data_path)
    df.columns = df.columns.str.strip()
    
    time_column = df.iloc[:, 0].values
    raw_data = df.iloc[:, 1:].values.astype(float)
    
    train_val_size = int(len(raw_data) * 0.8)+int(len(raw_data) * 0.1)
    test_data = raw_data[train_val_size:]
    test_times = time_column[train_val_size:]
    
    # 3. 归一化 (包含维度自动修复逻辑)
    scaler = None
    if args.use_norm:
        scaler_path = os.path.join(run_dir, "scaler.pkl")
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
            
        # [核心修复] 检查维度并适配
        expected_dim = scaler.mean.shape[0]
        actual_dim = test_data.shape[1]
        
        if actual_dim != expected_dim:
            logger.info(f"WARNING: Dimension mismatch! Data has {actual_dim} cols, Scaler expects {expected_dim} cols.")
            logger.info("Attempting to slice data to match scaler (Assumes last col is Target, first N-1 are features).")
            
            # 取前 (expected_dim - 1) 列作为特征，取最后一列作为 Target
            # 这样可以丢弃中间多余的特征列
            feature_cols = test_data[:, :expected_dim-1]
            target_col = test_data[:, -1:]
            test_data = np.hstack([feature_cols, target_col])
            
            logger.info(f"Data sliced to shape: {test_data.shape}")

        test_data = scaler.transform(test_data)

    # 4. 构建数据集 (capacity=0)
    full_dataset = WindPowerDataset(test_data, args.seq_len, args.pred_len, args.static_channels, 0)
    
    # 5. 模型推理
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
    
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_model.pth"), map_location=device))
    model.eval()

    all_preds = []
    all_targets_lowres = []
    all_times = []

    ptr = 0
    logger.info("Stitching windows...")
    
    with torch.no_grad():
        while ptr <= len(full_dataset):
            x_hist, x_ex_hist, x_ex_fut, x_stat, y = full_dataset[ptr]
            
            x_hist = x_hist.unsqueeze(0).to(device)
            x_ex_hist = x_ex_hist.unsqueeze(0).to(device)
            x_ex_fut = x_ex_fut.unsqueeze(0).to(device)
            # x_stat = torch.zeros((1, args.static_channels)).to(device) # 之前错误的置0操作已删除
            x_stat = x_stat.unsqueeze(0).to(device) # 正确使用数据集返回的 x_stat
            
            pred = model(x_hist, x_ex_hist, x_ex_fut, x_stat)
            
            all_preds.append(pred.cpu().numpy().reshape(-1))
            all_targets_lowres.append(y.numpy().reshape(-1))
            
            start_t = ptr + args.seq_len
            end_t = start_t + args.pred_len
            all_times.append(test_times[start_t:end_t])
            
            ptr += args.pred_len

    final_preds = np.concatenate(all_preds)
    final_targets_lowres = np.concatenate(all_targets_lowres)
    final_times_raw = np.concatenate(all_times)
    
    # 反归一化
    if args.use_norm and scaler is not None:
        final_preds = scaler.inverse_transform_column(final_preds.reshape(-1, 1), -1).flatten()
        final_targets_lowres = scaler.inverse_transform_column(final_targets_lowres.reshape(-1, 1), -1).flatten()

    final_preds[final_preds < 0] = 0
    final_targets_lowres[final_targets_lowres < 0] = 0

    # =================================================================
    # [新增] 输出完整预测序列 CSV (文件名修改)
    # =================================================================
    logger.info("Saving complete prediction sequence to CSV...")
    results_df = pd.DataFrame({
        'time': final_times_raw,
        'actual_power': final_targets_lowres,
        'predicted_power': final_preds
    })
    
    # 修改文件名使用 station_id
    results_csv_path = os.path.join(run_dir, f"{station_id}.csv")
    results_df.to_csv(results_csv_path, index=False)
    logger.info(f"Prediction results saved to: {results_csv_path}")

    # =================================================================
    # 电量计算
    # =================================================================
    logger.info("Calculating Energy Production...")
    
    # 1. 绘图用的曲线（始终使用降采样数据，确保对齐）
    _, pred_cum_e, _ = calculate_energy(final_preds, final_times_raw)
    _, act_cum_e_plot, _ = calculate_energy(final_targets_lowres, final_times_raw)
    
    total_pred_energy = pred_cum_e[-1] / 1000.0 # MWh
    
    # 2. 统计数值用的真实值（可选使用原始高频数据）
    total_act_energy_val = act_cum_e_plot[-1] / 1000.0 # 默认使用低频
    
    is_raw_used = False
    if args_p.use_raw_power:
        raw_total_val = load_raw_total_energy(args_p.raw_power_path, final_times_raw[0], final_times_raw[-1], logger)
        if raw_total_val is not None:
            total_act_energy_val = raw_total_val / 1000.0
            is_raw_used = True
    
    # 计算误差
    energy_error = total_pred_energy - total_act_energy_val
    energy_error_pct = (energy_error / total_act_energy_val) * 100 if total_act_energy_val != 0 else 0

    logger.info(f"--- Performance Report ---")
    logger.info(f"Total Actual Energy ({'Raw High-Res' if is_raw_used else 'Low-Res'}): {total_act_energy_val:.4f} MWh")
    logger.info(f"Total Pred Energy:   {total_pred_energy:.4f} MWh")
    logger.info(f"Energy Error:        {energy_error:.4f} MWh ({energy_error_pct:.2f}%)")

    # =================================================================
    # 可视化 (分离为两张长图)
    # =================================================================
    logger.info("Generating plots...")
    
    try:
        plot_times = [datetime.strptime(str(t), '%Y-%m-%d %H:%M:%S') for t in final_times_raw]
    except:
        plot_times = pd.to_datetime(final_times_raw)

    # --- 图 1: 功率 (Power) ---
    plt.figure(figsize=(70, 8))
    plt.plot(plot_times, final_targets_lowres, label='Actual Power (Low Res)', color='green', alpha=0.6, linewidth=1.5)
    plt.plot(plot_times, final_preds, label='Predicted Power', color='red', linestyle='--', alpha=0.8, linewidth=1.5)
    
    plt.ylabel("Power (kW)", fontsize=14)
    
    # ------------------ [修改开始] 增加准确率计算与显示 ------------------
    rmse = np.sqrt(np.mean((final_preds - final_targets_lowres) ** 2))
    mae = np.mean(np.abs(final_preds - final_targets_lowres))
    
    # 尝试从 args 中获取 capacity，如果不存在则使用测试集最大值兜底
    cap_val = getattr(args, 'capacity', None)
    if cap_val is None or cap_val <= 0:
        cap_val = np.max(final_targets_lowres)
        
    accuracy = (1 - (rmse / cap_val)) * 100
    
    plt.title(f"Power Prediction | RMSE: {rmse:.2f} kW | MAE: {mae:.2f} kW | Accuracy: {accuracy:.2f}%", fontsize=16)
    # ------------------ [修改结束] ---------------------------------------
    
    plt.legend(loc='upper left', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    plt.gcf().autofmt_xdate()
    
    plt.savefig(os.path.join(run_dir, "plot_power.png"), bbox_inches='tight')
    plt.close()

    # --- 图 2: 电量 (Energy) ---
    plt.figure(figsize=(70, 8))
    
    # 这里的曲线依然是 act_cum_e_plot (低频)，但标题里的数值是 total_act_energy_val (可能来自高频)
    plt.plot(plot_times, act_cum_e_plot, label='Actual Cumulative Energy (Aligned)', color='darkgreen', linewidth=2)
    plt.plot(plot_times, pred_cum_e, label='Predicted Cumulative Energy', color='darkred', linestyle='--', linewidth=2)
    
    plt.ylabel("Cumulative Energy (kWh)", fontsize=14)
    plt.xlabel("Timestamp", fontsize=14)
    
    title_str = f"Energy Production | Act: {total_act_energy_val:.2f} MWh | Pred: {total_pred_energy:.2f} MWh | Err: {energy_error_pct:.2f}%"
    if is_raw_used:
        title_str += " (Metric via Raw Data, Plot via Low Res)"
        
    plt.title(title_str, fontsize=16)
    plt.legend(loc='upper left', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    plt.gcf().autofmt_xdate()

    plt.savefig(os.path.join(run_dir, "plot_energy.png"), bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    predict_sequential()