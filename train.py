import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchtsmixer import TSMixerExt
import pandas as pd
import numpy as np
import os
import argparse
import pickle
import json
from datetime import datetime

# 导入自定义模块
from utils import EarlyStopping, StandardScaler
from dataset import WindPowerDataset
from losses import LossFactory
import test_process

def get_args():
    parser = argparse.ArgumentParser(description='TSMixer Wind Power Prediction')
    
    # 基础配置
    parser.add_argument('--seq_len', type=int, default=72, help='历史回顾窗口')
    parser.add_argument('--pred_len', type=int, default=72, help='预测未来窗口')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--lr', type=float, default=0.001)
    
    # 额定功率参数 (静态变量 & 准确率计算)
    parser.add_argument('--capacity', type=float, default=0, help='风机额定功率(KW)')

    # Loss 选择参数
    parser.add_argument('--loss', type=str, default='mse', 
                        help='选择损失函数: mse, mae, huber, smooth_l1, mixed')

    # 归一化开关
    parser.add_argument('--use_norm', action='store_true', help='是否使用归一化')

    # 通道配置
    parser.add_argument('--input_channels', type=int, default=1)
    parser.add_argument('--extra_channels', type=int, default=5)
    parser.add_argument('--static_channels', type=int, default=1)
    parser.add_argument('--hidden_channels', type=int, default=32)
    
    # 路径
    parser.add_argument('--data_path', type=str, default='2021031606_TimeXer.csv')
    
    return parser.parse_args()

def main():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # ================= 文件夹与日志设置 =================
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join("checkpoints", timestamp)
    os.makedirs(run_dir, exist_ok=True)
    
    best_model_path = os.path.join(run_dir, "best_model.pth")
    last_model_path = os.path.join(run_dir, "last_model.pth")
    args.model_save_path = best_model_path 
    
    print(f"Using device: {device}")
    print(f"Experiment Dir: {run_dir}")
    print(f"Capacity: {args.capacity} MW")
    
    with open(os.path.join(run_dir, "config.json"), 'w') as f:
        json.dump(vars(args), f, indent=4)

    # ================= 数据准备 =================
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"找不到数据文件: {args.data_path}")
    
    df = pd.read_csv(args.data_path)
    raw_data = df.iloc[:, 1:].values.astype(float) 

    train_size = int(len(raw_data) * 0.8)
    train_data = raw_data[:train_size] 
    test_data = raw_data[train_size:]  

    # ================= 归一化处理 =================
    scaler = None
    if args.use_norm:
        print("Applying Standardization...")
        scaler = StandardScaler()
        scaler.fit(train_data) 
        
        train_data = scaler.transform(train_data)
        test_data = scaler.transform(test_data)
        
        with open(os.path.join(run_dir, "scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)

    # ================= DataLoader =================
    train_dataset = WindPowerDataset(train_data, args.seq_len, args.pred_len, args.static_channels, 0)
    test_dataset = WindPowerDataset(test_data, args.seq_len, args.pred_len, args.static_channels, 0) 

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # ================= 模型初始化 =================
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

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    try:
        criterion = LossFactory.get_loss(args.loss)
    except ValueError as e:
        print(e)
        return

    early_stopping = EarlyStopping(patience=args.patience, verbose=True, path=best_model_path)

    # ================= 训练循环 =================
    print(f"Starting training for {args.epochs} epochs with {args.loss} loss...")
    for epoch in range(args.epochs):
        # --- Train ---
        model.train()
        train_loss = 0
        for x_hist, x_ex_hist, x_ex_fut, x_stat, y in train_loader:
            x_hist, x_ex_hist, x_ex_fut, x_stat, y = [t.to(device) for t in [x_hist, x_ex_hist, x_ex_fut, x_stat, y]]

            optimizer.zero_grad()
            prediction = model(x_hist, x_ex_hist, x_ex_fut, x_stat)
            loss = criterion(prediction, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)

        # --- Validation ---
        model.eval()
        val_loss = 0 
        total_se_real = 0 
        total_samples = 0
        
        with torch.no_grad():
            for x_hist, x_ex_hist, x_ex_fut, x_stat, y in val_loader:
                x_hist, x_ex_hist, x_ex_fut, x_stat, y = [t.to(device) for t in [x_hist, x_ex_hist, x_ex_fut, x_stat, y]]

                preds = model(x_hist, x_ex_hist, x_ex_fut, x_stat)
                
                v_loss = criterion(preds, y)
                val_loss += v_loss.item()
                
                # 反归一化计算真实指标
                if args.use_norm and scaler is not None:
                    preds_real = scaler.inverse_transform_column(preds.cpu().numpy(), -1)
                    y_real = scaler.inverse_transform_column(y.cpu().numpy(), -1)
                else:
                    preds_real = preds.cpu().numpy()
                    y_real = y.cpu().numpy()
                
                total_se_real += np.sum((preds_real - y_real) ** 2)
                total_samples += y.numel()

        avg_val_loss = val_loss / len(val_loader)
        real_rmse = np.sqrt(total_se_real / total_samples)
        # 计算准确率: 1 - RMSE / Capacity
        accuracy = (1 - (real_rmse / args.capacity)) * 100

        print(f"Epoch {epoch+1} | Loss: {avg_val_loss:.5f} | RMSE: {real_rmse:.4f} | Acc: {accuracy:.2f}%")

        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered!")
            break

    # ================= 结束处理 =================
    torch.save(model.state_dict(), last_model_path)
    print(f"Last model saved to {last_model_path}")
    print(f"Best model saved to {best_model_path}")

    print("\nInvoking final test process...")
    test_process.final_test(args)

if __name__ == "__main__":
    main()