#自动检测外生数量
import random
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
    parser.add_argument('--capacity', type=float, default=49500, help='风机额定功率(KW)')
    parser.add_argument('--loss', type=str, default='mse', help='选择损失函数: mse, mae, mixed等')
    parser.add_argument('--use_norm',action='store_true', help='是否使用归一化')

    # --- 模型架构参数 ---
    parser.add_argument('--input_channels', type=int, default=1)
    parser.add_argument('--static_channels', type=int, default=1)
    parser.add_argument('--hidden_channels', type=int, default=32)
    parser.add_argument('--num_blocks', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--normalize_before', type=bool, default=False, help='是否使用Pre-Norm')
    parser.add_argument('--norm_type', type=str, default='layer', choices=['layer', 'batch'])
    parser.add_argument('--station_id',type=str,default='1301110503')
    parser.add_argument('--data_path', type=str,default='datasets/train/1301110503/1301110503.csv')
    
    return parser.parse_args()

def set_seed(seed=19260817):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    args = get_args()
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # ================= 文件夹与日志设置 =================
    # timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join("checkpoints", args.station_id)
    os.makedirs(run_dir, exist_ok=True)
    
    # 初始化 Logger
    log_path = os.path.join(run_dir, "train.log")
    logger = Logger(log_path)
    
    best_model_path = os.path.join(run_dir, "best_model.pth")
    last_model_path = os.path.join(run_dir, "last_model.pth")
    args.model_save_path = best_model_path 
    
    logger.info(f"Using device: {device} | Experiment Dir: {run_dir}")
    logger.info(f"Capacity: {args.capacity} KW | Scheduler: {args.use_scheduler}")

    # ================= 数据准备与自动检测 =================
    if not os.path.exists(args.data_path):
        logger.info(f"FileNotFoundError: 找不到数据文件: {args.data_path}")
        raise FileNotFoundError(f"找不到数据文件: {args.data_path}")
    
    df = pd.read_csv(args.data_path)
    # 输出选定的列名
    column_names = df.columns.tolist()
    column_export_path = os.path.join(run_dir, "columns.txt")
    with open(column_export_path, 'w', encoding='utf-8') as f:
        for col in column_names:
            f.write(f"{col}\n")
    
    # 自动计算 extra_channels
    raw_data = df.iloc[:, 1:].values.astype(float) 
    
    detected_extra_channels = raw_data.shape[1] - args.input_channels
    args.extra_channels = detected_extra_channels
    
    logger.info(f"Auto-detected dataset shape: {raw_data.shape}")
    logger.info(f"Auto-detected extra_channels: {args.extra_channels}")
    
    # 写入配置到 json
    with open(os.path.join(run_dir, "config.json"), 'w') as f:
        json.dump(vars(args), f, indent=4)

    # 8:1:1 数据划分逻辑 ---
    total_len = len(raw_data)
    train_size = int(total_len * 0.8)
    val_size = int(total_len * 0.1)
    # test_size = total_len - train_size - val_size # 剩余给测试集

    # 1. 训练集: 前 80%
    train_data = raw_data[:train_size] 

    val_start_idx = train_size - args.seq_len
    val_data = raw_data[val_start_idx : train_size + val_size]

    # 3. 测试集: 最后 10% (需回溯 seq_len)
    test_start_idx = train_size + val_size - args.seq_len
    test_data = raw_data[test_start_idx:]

    logger.info(f"Split Sizes | Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")

    scaler = None
    if args.use_norm:
        logger.info("Applying Standardization...")
        scaler = StandardScaler()
        
        # scaler.fit(train_data) 
        
        scaler.fit(raw_data) 
        # 应用到所有数据集
        train_data = scaler.transform(train_data)
        val_data = scaler.transform(val_data)
        test_data = scaler.transform(test_data)
        
        with open(os.path.join(run_dir, "scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)

    # Dataloader 设置
    # 训练集
    train_dataset = WindPowerDataset(train_data, args.seq_len, args.pred_len, args.static_channels, 0)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    
    # 验证集 (用于早停和学习率调度)
    val_dataset = WindPowerDataset(val_data, args.seq_len, args.pred_len, args.static_channels, 0) 
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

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
            current_batch_size = x_hist.shape[0] 
            # 构造全0输入 (归一化后 0 = 均值)
            x_hist_fake = torch.full((current_batch_size, args.seq_len, args.input_channels), 0.0).float()
            x_hist = x_hist_fake.to(device)
            x_ex_hist, x_ex_fut, x_stat, y = [t.to(device) for t in [x_ex_hist, x_ex_fut, x_stat, y]]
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
        test.final_test(args, logger=logger)
    except Exception as e:
        logger.info(f"ERROR during final test: {e}")

if __name__ == "__main__":
    main()