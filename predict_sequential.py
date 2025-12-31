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

# 显式导入 StandardScaler
from utils import Logger, StandardScaler
from dataset import WindPowerDataset

def get_args():
    parser = argparse.ArgumentParser(description='TSMixer Sequential Prediction Stitching')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints/bigger_args_best', help='检查点文件夹路径')
    parser.add_argument('--data_path', type=str, default='datesets/2021031606_TimeXer.csv', help='原始数据路径')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()

def predict_sequential():
    args_p = get_args()
    device = args_p.device
    
    print(f"Using checkpoint: {args_p.checkpoint_dir}")
    
    # 1. 加载配置
    config_path = os.path.join(args_p.checkpoint_dir, "config.json")
    with open(config_path, 'r') as f:
        train_args_dict = json.load(f)
        args = argparse.Namespace(**train_args_dict)
    
    run_dir = args_p.checkpoint_dir
    log_path = os.path.join(run_dir, "sequential_predict.log")
    logger = Logger(log_path)
    
    logger.info(f"Starting sequential prediction stitching for {run_dir}")

    # 2. 数据准备
    df = pd.read_csv(args_p.data_path)
    time_column = df.iloc[:, 0].values
    raw_data = df.iloc[:, 1:].values.astype(float)
    
    train_size = int(len(raw_data) * 0.8)
    test_data = raw_data[train_size:]
    test_times = time_column[train_size:]
    
    # 3. 归一化处理
    scaler = None
    if args.use_norm:
        scaler_path = os.path.join(run_dir, "scaler.pkl")
        logger.info(f"Loading scaler from {scaler_path}")
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
        test_data = scaler.transform(test_data)

    # 4. 使用官方 Dataset 构建数据流
    # 注意：这里 capacity 传入 0，与训练时的逻辑保持一致！
    full_dataset = WindPowerDataset(test_data, args.seq_len, args.pred_len, args.static_channels, 0)
    
    # 5. 模型加载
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
    all_targets = []
    all_times = []

    # 6. 顺序拼接推理逻辑
    ptr = 0
    logger.info("Stitching windows by pred_len step...")
    
    with torch.no_grad():
        while ptr <= len(full_dataset):
            # 获取数据
            x_hist, x_ex_hist, x_ex_fut, x_stat, y = full_dataset[ptr]
            
            # 增加 batch 维度并转到 device
            x_hist = x_hist.unsqueeze(0).to(device)
            x_ex_hist = x_ex_hist.unsqueeze(0).to(device)
            x_ex_fut = x_ex_fut.unsqueeze(0).to(device)
            x_stat = x_stat.unsqueeze(0).to(device)
            
            # 预测
            pred = model(x_hist, x_ex_hist, x_ex_fut, x_stat)
            
            all_preds.append(pred.cpu().numpy().reshape(-1))
            all_targets.append(y.numpy().reshape(-1))
            
            # 对应的时间戳
            start_t = ptr + args.seq_len
            end_t = start_t + args.pred_len
            all_times.append(test_times[start_t:end_t])
            
            ptr += args.pred_len

    # 7. 合并数据
    final_preds = np.concatenate(all_preds)
    final_targets = np.concatenate(all_targets)
    final_times_raw = np.concatenate(all_times)
    
    # 8. 反归一化
    if args.use_norm and scaler is not None:
        # 严格按照最后一列进行反归一化
        final_preds = scaler.inverse_transform_column(final_preds.reshape(-1, 1), -1).flatten()
        final_targets = scaler.inverse_transform_column(final_targets.reshape(-1, 1), -1).flatten()

    final_preds[final_preds < 0] = 0
    
    # 9. 计算拼接后的指标
    mse = np.mean((final_preds - final_targets) ** 2)
    rmse = np.sqrt(mse)
    # 使用 args.capacity 进行指标计算，因为这是用于评估的常数
    capacity_denom = args.capacity if args.capacity > 0 else 1.0
    accuracy = (1 - (rmse / capacity_denom)) * 100

    logger.info(f"Sequential Stitching Result - RMSE: {rmse:.4f}, Accuracy: {accuracy:.2f}%")

    # 10. 保存 CSV
    res_df = pd.DataFrame({
        'Timestamp': final_times_raw,
        'Actual': final_targets,
        'Predicted': final_preds
    })
    csv_path = os.path.join(run_dir, "sequential_stitched_res.csv")
    res_df.to_csv(csv_path, index=False)
    logger.info(f"CSV saved to {csv_path}")

    # 11. 可视化
    plt.figure(figsize=(75, 8))
    plot_len = min(len(final_targets), 3000)
    
    try:
        plot_times = [datetime.strptime(str(t), '%Y-%m-%d %H:%M:%S') for t in final_times_raw[:plot_len]]
    except:
        plot_times = pd.to_datetime(final_times_raw[:plot_len])

    plt.plot(plot_times, final_targets[:plot_len], label='Actual', color='green', alpha=0.6)
    plt.plot(plot_times, final_preds[:plot_len], label='Predicted', color='red', linestyle='--', alpha=0.8)
    
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    plt.gcf().autofmt_xdate()
    plt.title(f"Sequential Predicted vs Actual | RMSE: {rmse:.2f} | Acc: {accuracy:.2f}%")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    img_path = os.path.join(run_dir, "sequential_stitched_plot.png")
    plt.savefig(img_path, bbox_inches='tight')
    plt.close()
    logger.info(f"Plot saved to {img_path}")

if __name__ == "__main__":
    predict_sequential()