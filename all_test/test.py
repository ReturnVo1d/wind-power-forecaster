import torch
from torch.utils.data import DataLoader
from torchtsmixer import TSMixerExt
import pandas as pd
import numpy as np
import pickle
import os
import json
import matplotlib
# 强制使用Agg后端防止Xshell弹窗
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataset import WindPowerDataset
from utils import Logger  # 确保导入 Logger

def final_test(args, logger=None):
    """
    独立测试函数：用于在训练结束后进行性能评估和可视化。
    修改点：
    1. 同步所有模型架构参数。
    2. 支持 Logger 记录，将测试结果输出到实验文件夹的日志文件中。
    3. 【新增】metrics.json 中包含场站编号和测试集起止时间。
    """
    # 自动定位运行目录
    run_dir = os.path.dirname(args.model_save_path)
    
    # 如果外部没有传入 logger，则内部初始化一个指向实验目录的 logger
    if logger is None:
        log_path = os.path.join(run_dir, "train.log")
        logger = Logger(log_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"\n{'='*20} 开始最终独立测试 {'='*20}")
    logger.info(f"Loading resources from: {run_dir}")

    # ================= 数据准备 =================
    df = pd.read_csv(args.data_path)
    
    # 【新增】解析场站编号 (假设 data_path 类似 "datasets/2021031606/2021031606.csv")
    # 取倒数第二个路径分量作为编号，或者取文件名去掉后缀
    try:
        station_id = os.path.splitext(os.path.basename(args.data_path))[0]
    except:
        station_id = "unknown"

    # 【新增】提取时间列并划分测试集时间范围
    # 假设第一列是时间，读取并转换为字符串
    time_col = df.iloc[:, 0].values
    raw_data = df.iloc[:, 1:].values.astype(float)
    
    # 严格保持与训练脚本一致的测试集划分（后10%）
    train_size = int(len(raw_data) * 0.8)+int(len(raw_data) * 0.1)
    test_data = raw_data[train_size:]
    
    # 获取测试集对应的时间切片
    test_times = time_col[train_size:]
    test_start_str = str(test_times[0])
    test_end_str = str(test_times[-1])
    
    # ================= 归一化处理 =================
    scaler = None
    scaler_path = os.path.join(run_dir, "scaler.pkl")
    
    if args.use_norm:
        if os.path.exists(scaler_path):
            logger.info(f"Loading scaler from {scaler_path}...")
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            test_data = scaler.transform(test_data)
        else:
            logger.info(f"Warning: use_norm is True but {scaler_path} not found!")

    # 构造 DataLoader
    test_dataset = WindPowerDataset(test_data, args.seq_len, args.pred_len, args.static_channels, 0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # ================= 模型初始化 =================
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

    # 加载最优权重
    if os.path.exists(args.model_save_path):
        logger.info(f"Loading best model weights from {args.model_save_path}...")
        model.load_state_dict(torch.load(args.model_save_path, map_location=device))
    else:
        logger.info(f"Error: Model file {args.model_save_path} not found!")
        raise FileNotFoundError(f"Model file {args.model_save_path} not found!")

    model.eval()
    all_preds = []
    all_targets = []
    all_inputs = [] 

    # ================= 推理阶段 =================
    logger.info("Running inference...")
    with torch.no_grad():
        for x_hist, x_ex_hist, x_ex_fut, x_stat, y in test_loader:
            x_hist = x_hist.to(device)
            x_ex_hist = x_ex_hist.to(device)
            x_ex_fut = x_ex_fut.to(device)
            x_stat = x_stat.to(device)
            y = y.to(device)

            preds = model(x_hist, x_ex_hist, x_ex_fut, x_stat)
            
            all_preds.append(preds.cpu().numpy())
            all_targets.append(y.cpu().numpy())
            all_inputs.append(x_hist.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    all_inputs = np.concatenate(all_inputs, axis=0)

    # 反归一化
    if args.use_norm and scaler is not None:
        logger.info("Applying inverse transform to predictions, targets and inputs...")
        all_preds = scaler.inverse_transform_column(all_preds, -1)
        all_targets = scaler.inverse_transform_column(all_targets, -1)
        all_inputs = scaler.inverse_transform_column(all_inputs, -1)

    # 物理约束
    logger.info("Post-processing: Clamping negative predictions to 0...")
    all_preds[all_preds < 0] = 0

    # ================= 计算各项指标 =================
    mse = np.mean((all_preds - all_targets) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(all_preds - all_targets))
    capacity_denom = args.capacity if args.capacity > 0 else 1.0
    accuracy = (1 - (rmse / capacity_denom)) * 100
    
    logger.info(f"Final Test Global MSE: {mse:.4f}")
    logger.info(f"Final Test Global RMSE: {rmse:.4f}")
    logger.info(f"Final Test Global MAE: {mae:.4f}")
    logger.info(f"Final Test Global Accuracy: {accuracy:.2f}%")

    # ================= 保存指标 =================
    metrics_dict = {
        "station_id": station_id,          # 【新增】场站编号
        "test_start_time": test_start_str, # 【新增】测试集开始时间
        "test_end_time": test_end_str,     # 【新增】测试集结束时间
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "accuracy": float(accuracy),
        "capacity_used": float(args.capacity)
    }
    
    metrics_path = os.path.join(run_dir, "metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics_dict, f, indent=4)
    logger.info(f"Metrics saved to: {metrics_path}")

    # ================= 可视化模块 =================
    logger.info("Generating visualization plots...")
    vis_dir = os.path.join(run_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    num_samples = 6
    total_len = len(all_preds)
    sample_indices = np.linspace(0, total_len - 1, num_samples, dtype=int)

    for i, idx in enumerate(sample_indices):
        input_seq = all_inputs[idx].flatten() 
        target_seq = all_targets[idx].flatten()
        pred_seq = all_preds[idx].flatten()

        local_rmse = np.sqrt(np.mean((pred_seq - target_seq) ** 2))
        local_acc = (1 - (local_rmse / capacity_denom)) * 100

        plt.figure(figsize=(12, 6))
        history_steps = np.arange(-args.seq_len, 0)
        future_steps = np.arange(0, args.pred_len)

        plt.plot(history_steps, input_seq, label='History (Input)', color='#1f77b4', linewidth=1.5)
        plt.plot(future_steps, target_seq, label='Ground Truth', color='#2ca02c', linewidth=2, marker='.')
        plt.plot(future_steps, pred_seq, label='Prediction', color='#d62728', linestyle='--', linewidth=2, marker='x')

        plt.title(f"Sample Index: {idx} | RMSE: {local_rmse:.2f} | Acc: {local_acc:.2f}%", fontsize=14)
        plt.xlabel("Time Steps", fontsize=12)
        plt.ylabel("Wind Power Value", fontsize=12)
        plt.axvline(x=0, color='black', linestyle=':', alpha=0.8, label='Forecast Origin')
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)

        save_path = os.path.join(vis_dir, f"sample_{idx}_acc_{local_acc:.2f}.png")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        
    logger.info(f"Visualization plots saved to: {vis_dir}")
    logger.info(f"{'='*20} 测试结束 {'='*20}\n")