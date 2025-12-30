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

def final_test(args):
    """
    独立测试函数：用于在训练结束后进行性能评估和可视化。
    修改点：同步了所有TSMixerExt的模型架构参数，防止权重加载报错。
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*20} 开始最终独立测试 {'='*20}")
    
    # 自动定位运行目录和相关资源
    run_dir = os.path.dirname(args.model_save_path)
    print(f"Loading resources from: {run_dir}")

    # ================= 数据准备 =================
    df = pd.read_csv(args.data_path)
    raw_data = df.iloc[:, 1:].values.astype(float)
    
    # 严格保持与训练脚本一致的测试集划分（后20%）
    train_size = int(len(raw_data) * 0.8)
    test_data = raw_data[train_size:]
    
    # ================= 归一化处理 =================
    scaler = None
    scaler_path = os.path.join(run_dir, "scaler.pkl")
    
    if args.use_norm:
        if os.path.exists(scaler_path):
            print(f"Loading scaler from {scaler_path}...")
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            test_data = scaler.transform(test_data)
        else:
            print(f"Warning: use_norm is True but {scaler_path} not found!")

    # 构造 DataLoader (静态特征输入置0)
    test_dataset = WindPowerDataset(test_data, args.seq_len, args.pred_len, args.static_channels, 0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # ================= 模型初始化 =================
    # 【核心修复】：同步所有架构参数，确保与训练时创建的模型结构100%一致
    model = TSMixerExt(
        sequence_length=args.seq_len,
        prediction_length=args.pred_len,
        input_channels=args.input_channels,
        extra_channels=args.extra_channels,
        static_channels=args.static_channels,
        output_channels=1,
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,      # 使用args中的配置
        dropout_rate=args.dropout,       # 使用args中的配置
        normalize_before=args.normalize_before, # 解决权重冲突的关键
        norm_type=args.norm_type,               # 解决权重冲突的关键
        activation_fn="relu"
    ).to(device)

    # 加载最优权重
    if os.path.exists(args.model_save_path):
        print(f"Loading best model weights from {args.model_save_path}...")
        model.load_state_dict(torch.load(args.model_save_path, map_location=device))
    else:
        raise FileNotFoundError(f"Model file {args.model_save_path} not found!")

    model.eval()
    all_preds = []
    all_targets = []
    all_inputs = [] 

    # ================= 推理阶段 =================
    print("Running inference...")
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
        print("Applying inverse transform to predictions, targets and inputs...")
        all_preds = scaler.inverse_transform_column(all_preds, -1)
        all_targets = scaler.inverse_transform_column(all_targets, -1)
        # 输入序列通常也包含在反归一化范围内，用于可视化
        all_inputs = scaler.inverse_transform_column(all_inputs, -1)

    # 物理约束：风电功率不会出现负值
    print("Post-processing: Clamping negative predictions to 0...")
    all_preds[all_preds < 0] = 0

    # ================= 计算各项指标 =================
    # 1. MSE
    mse = np.mean((all_preds - all_targets) ** 2)
    # 2. RMSE
    rmse = np.sqrt(mse)
    # 3. MAE
    mae = np.mean(np.abs(all_preds - all_targets))
    # 4. Accuracy (1 - RMSE/Capacity)
    capacity_denom = args.capacity if args.capacity > 0 else 1.0
    accuracy = (1 - (rmse / capacity_denom)) * 100
    
    print(f"Final Test Global MSE: {mse:.4f}")
    print(f"Final Test Global RMSE: {rmse:.4f}")
    print(f"Final Test Global MAE: {mae:.4f}")
    print(f"Final Test Global Accuracy: {accuracy:.2f}%")

    # ================= 保存指标 =================
    metrics_dict = {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "accuracy": float(accuracy),
        "capacity_used": float(args.capacity),
        "config": vars(args) # 同时保存配置副本
    }
    
    metrics_path = os.path.join(run_dir, "metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics_dict, f, indent=4)
    print(f"Metrics saved to: {metrics_path}")

    # ================= 可视化模块 =================
    print("Generating visualization plots...")
    vis_dir = os.path.join(run_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    # 选取均匀分布的样本进行展示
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
        
        # 建立时间轴
        history_steps = np.arange(-args.seq_len, 0)
        future_steps = np.arange(0, args.pred_len)

        # 绘制历史数据
        plt.plot(history_steps, input_seq, label='History (Input)', color='#1f77b4', linewidth=1.5)
        # 绘制真实未来
        plt.plot(future_steps, target_seq, label='Ground Truth', color='#2ca02c', linewidth=2, marker='.')
        # 绘制预测未来
        plt.plot(future_steps, pred_seq, label='Prediction', color='#d62728', linestyle='--', linewidth=2, marker='x')

        plt.title(f"Sample Index: {idx} | RMSE: {local_rmse:.2f} | Acc: {local_acc:.2f}%", fontsize=14)
        plt.xlabel("Time Steps (Relative to Forecast Point)", fontsize=12)
        plt.ylabel("Wind Power Value", fontsize=12)
        plt.axvline(x=0, color='black', linestyle=':', alpha=0.8, label='Forecast Origin')
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)

        save_path = os.path.join(vis_dir, f"sample_{idx}_acc_{local_acc:.2f}.png")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        
    print(f"Visualization plots saved to: {vis_dir}")
    print(f"{'='*20} 测试结束 {'='*20}\n")