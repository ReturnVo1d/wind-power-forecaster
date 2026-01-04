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
from utils import EarlyStopping, StandardScaler, Logger 
from dataset import WindPowerDataset
from losses import LossFactory
import all_test.test as test

def get_args():
    parser = argparse.ArgumentParser(description='TSMixer Wind Power Prediction')
    
    # --- 基础训练配置 ---
    parser.add_argument('--seq_len', type=int, default=72, help='历史回顾窗口')
    parser.add_argument('--pred_len', type=int, default=72, help='预测未来窗口')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--patience', type=int, default=15, help='早停耐心值')
    parser.add_argument('--lr', type=float, default=0.001)
    
    # --- 学习率调度器参数 ---
    parser.add_argument('--use_scheduler', action='store_true', help='是否启用学习率自动衰减')
    parser.add_argument('--sched_patience', type=int, default=5, help='调度器耐心值(需小于patience)')
    parser.add_argument('--sched_factor', type=float, default=0.5, help='学习率衰减因子')

    # --- 额定功率与指标参数 ---
    parser.add_argument('--capacity', type=float, default=0, help='风机额定功率(KW)')
    parser.add_argument('--loss', type=str, default='mse', help='选择损失函数: mse, mae, mixed等')
    parser.add_argument('--use_norm', action='store_true', help='是否使用归一化')

    # --- 模型架构参数 ---
    parser.add_argument('--input_channels', type=int, default=1)
    parser.add_argument('--extra_channels', type=int, default=5)
    parser.add_argument('--static_channels', type=int, default=1)
    parser.add_argument('--hidden_channels', type=int, default=32)
    parser.add_argument('--num_blocks', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--normalize_before', type=bool, default=False, help='是否使用Pre-Norm')
    parser.add_argument('--norm_type', type=str, default='layer', choices=['layer', 'batch'])
    
    parser.add_argument('--data_path', type=str, default='2021031606_TimeXer.csv')
    
    return parser.parse_args()

def main():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # ================= 文件夹与日志设置 =================
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join("checkpoints", timestamp)
    os.makedirs(run_dir, exist_ok=True)
    
    # 初始化 Logger
    log_path = os.path.join(run_dir, "train.log")
    logger = Logger(log_path)
    
    best_model_path = os.path.join(run_dir, "best_model.pth")
    last_model_path = os.path.join(run_dir, "last_model.pth")
    args.model_save_path = best_model_path 
    
    logger.info(f"Using device: {device} | Experiment Dir: {run_dir}")
    logger.info(f"Capacity: {args.capacity} KW | Scheduler: {args.use_scheduler}")
    
    with open(os.path.join(run_dir, "config.json"), 'w') as f:
        json.dump(vars(args), f, indent=4)

    # ================= 数据准备 =================
    if not os.path.exists(args.data_path):
        logger.info(f"FileNotFoundError: 找不到数据文件: {args.data_path}")
        raise FileNotFoundError(f"找不到数据文件: {args.data_path}")
    
    df = pd.read_csv(args.data_path)
    raw_data = df.iloc[:, 1:].values.astype(float) 

    train_size = int(len(raw_data) * 0.8)
    train_data = raw_data[:train_size] 
    test_data = raw_data[train_size:] 

    scaler = None
    if args.use_norm:
        logger.info("Applying Standardization...")
        scaler = StandardScaler().fit(train_data) 
        train_data = scaler.transform(train_data)
        test_data = scaler.transform(test_data)
        with open(os.path.join(run_dir, "scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)

    # Dataloader 等设置保持不变...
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
        num_blocks=args.num_blocks,
        dropout_rate=args.dropout,
        normalize_before=args.normalize_before,
        norm_type=args.norm_type
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    scheduler = None
    if args.use_scheduler:
        logger.info(f"Init Scheduler: factor={args.sched_factor}, patience={args.sched_patience}")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=args.sched_factor, 
            patience=args.sched_patience, verbose=True
        )

    try:
        criterion = LossFactory.get_loss(args.loss)
    except ValueError as e:
        logger.info(str(e))
        return

    early_stopping = EarlyStopping(patience=args.patience, verbose=True, path=best_model_path, trace_func=logger.info)

    # ================= 训练循环 =================
    logger.info(f"Starting training for {args.epochs} epochs with {args.loss} loss...")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        for x_hist, x_ex_hist, x_ex_fut, x_stat, y in train_loader:
            x_hist, x_ex_hist, x_ex_fut, x_stat, y = [t.to(device) for t in [x_hist, x_ex_hist, x_ex_fut, x_stat, y]]
            optimizer.zero_grad()
            loss = criterion(model(x_hist, x_ex_hist, x_ex_fut, x_stat), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # --- Validation ---
        model.eval()
        val_loss, total_se_real, total_samples = 0, 0, 0
        with torch.no_grad():
            for x_hist, x_ex_hist, x_ex_fut, x_stat, y in val_loader:
                x_hist, x_ex_hist, x_ex_fut, x_stat, y = [t.to(device) for t in [x_hist, x_ex_hist, x_ex_fut, x_stat, y]]
                preds = model(x_hist, x_ex_hist, x_ex_fut, x_stat)
                val_loss += criterion(preds, y).item()
                
                # 反归一化
                p_real = scaler.inverse_transform_column(preds.cpu().numpy(), -1) if scaler else preds.cpu().numpy()
                y_real = scaler.inverse_transform_column(y.cpu().numpy(), -1) if scaler else y.cpu().numpy()
                
                p_real[p_real < 0] = 0
                total_se_real += np.sum((p_real - y_real) ** 2)
                total_samples += y.numel()

        avg_val_loss = val_loss / len(val_loader)
        real_rmse = np.sqrt(total_se_real / total_samples)
        cap = args.capacity if args.capacity > 0 else 1.0
        accuracy = (1 - (real_rmse / cap)) * 100
        cur_lr = optimizer.param_groups[0]['lr']

        logger.info(f"Epoch {epoch+1} | Val Loss: {avg_val_loss:.5f} | RMSE: {real_rmse:.4f} | Acc: {accuracy:.2f}% | LR: {cur_lr:.6f}")

        if scheduler:
            scheduler.step(avg_val_loss)

        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            logger.info("Early stopping triggered!")
            break

    # ================= 训练结束，保存模型并开始测试 =================
    torch.save(model.state_dict(), last_model_path)
    
    logger.info("\n" + "="*40)
    logger.info("Training Finished. Starting Final Test Process...")
    logger.info("="*40)
    
    try:
        # 执行测试流程
        test.final_test(args,logger=logger)
    except Exception as e:
        logger.info(f"ERROR during final test: {e}")

if __name__ == "__main__":
    main()