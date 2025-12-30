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
    独立测试函数
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*20} 开始最终独立测试 {'='*20}")
    
    run_dir = os.path.dirname(args.model_save_path)
    print(f"Loading resources from: {run_dir}")

    # 读取数据
    df = pd.read_csv(args.data_path)
    raw_data = df.iloc[:, 1:].values.astype(float)
    
    # 划分测试集
    train_size = int(len(raw_data) * 0.8)
    test_data = raw_data[train_size:]
    
    # 归一化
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

    # 构造 DataLoader (static输入置0)
    test_dataset = WindPowerDataset(test_data, args.seq_len, args.pred_len, args.static_channels, 0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # 加载模型
    model = TSMixerExt(
        sequence_length=args.seq_len,
        prediction_length=args.pred_len,
        input_channels=args.input_channels,
        extra_channels=args.extra_channels,
        static_channels=args.static_channels,
        output_channels=1,
        hidden_channels=args.hidden_channels,
        num_blocks=2,
        dropout_rate=0.1,
        activation_fn="relu"
    ).to(device)

    if os.path.exists(args.model_save_path):
        print(f"Loading best model from {args.model_save_path}...")
        model.load_state_dict(torch.load(args.model_save_path))
    else:
        raise FileNotFoundError(f"Model file {args.model_save_path} not found!")

    model.eval()
    all_preds = []
    all_targets = []
    all_inputs = [] 

    # 推理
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
        all_inputs = scaler.inverse_transform_column(all_inputs, -1)

    # 【新增】测试阶段：负值置零
    print("Post-processing: Clamping negative predictions to 0...")
    all_preds[all_preds < 0] = 0

    # ================= 计算各项指标 =================
    # 1. MSE
    mse = np.mean((all_preds - all_targets) ** 2)
    # 2. RMSE
    rmse = np.sqrt(mse)
    # 3. MAE (Mean Absolute Error)
    mae = np.mean(np.abs(all_preds - all_targets))
    # 4. Accuracy
    capacity_denom = args.capacity if args.capacity > 0 else 1.0
    accuracy = (1 - (rmse / capacity_denom)) * 100
    
    print(f"Final Test Global MSE: {mse:.4f}")
    print(f"Final Test Global RMSE: {rmse:.4f}")
    print(f"Final Test Global MAE: {mae:.4f}")
    print(f"Final Test Global Accuracy: {accuracy:.2f}%")

    # ================= 保存指标到 JSON =================
    metrics_dict = {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "accuracy": float(accuracy),
        "capacity_used": float(args.capacity)
    }
    
    metrics_path = os.path.join(run_dir, "metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics_dict, f, indent=4)
    print(f"Metrics saved to: {metrics_path}")

    # ================= 可视化模块 =================
    print("Generating visualization plots...")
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

        plt.plot(history_steps, input_seq, label='History (Input)', color='blue', linewidth=1.5)
        plt.plot(future_steps, target_seq, label='Ground Truth', color='green', linewidth=2, marker='.')
        plt.plot(future_steps, pred_seq, label='Prediction', color='red', linestyle='--', linewidth=2, marker='x')

        plt.title(f"Sample Index: {idx} | RMSE: {local_rmse:.2f} | Acc: {local_acc:.2f}%", fontsize=14)
        plt.xlabel("Time Steps", fontsize=12)
        plt.ylabel("Wind Power", fontsize=12)
        plt.axvline(x=0, color='gray', linestyle=':', alpha=0.6)
        plt.legend()
        plt.grid(True, alpha=0.3)

        save_path = os.path.join(vis_dir, f"sample_{idx}_acc_{local_acc:.2f}.png")
        plt.savefig(save_path)
        plt.close()
        
    print(f"Visualization plots saved to: {vis_dir}")
    print(f"{'='*20} 测试结束 {'='*20}\n")