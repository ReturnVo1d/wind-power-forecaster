#部署状态的预测测试，一次输入同一起报时间的185个数据进行预测
import sys
import torch
import pandas as pd
import numpy as np
import pickle
import os
import json
import argparse
import matplotlib
# 强制使用Agg后端
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchtsmixer import TSMixerExt
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)
from utils import Logger

# ================= 配置 =================
TIME_STEP_HOURS = 6  # 时间步长 6小时

def get_args():
    parser = argparse.ArgumentParser(description='TSMixer Forecast Evaluation')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints/20260108_173902', help='训练好的模型检查点目录')
    parser.add_argument('--data_path', default='datasets/1110027/forecast',type=str, help='包含待预测CSV文件的目录')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()

def run_evaluation():
    args_p = get_args()
    device = args_p.device

    # 1. 准备输出目录 (在 forecast_dir 下创建子文件夹)
    output_dir = os.path.join(args_p.checkpoint_dir, "evaluation_outputs")
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化日志
    log_path = os.path.join(output_dir, "energy_eval.log")
    logger = Logger(log_path)
    logger.info(f"{'='*20} 开始电量偏差评估 {'='*20}")
    logger.info(f"模型来源: {args_p.checkpoint_dir}")
    logger.info(f"数据来源: {args_p.data_path}")
    logger.info(f"结果输出: {output_dir}")

    # 2. 加载训练配置
    config_path = os.path.join(args_p.checkpoint_dir, "config.json")
    with open(config_path, 'r') as f:
        args = argparse.Namespace(**json.load(f))

    # 3. 加载归一化器
    scaler = None
    scaler_path = os.path.join(args_p.checkpoint_dir, "scaler.pkl")
    if args.use_norm:
        if os.path.exists(scaler_path):
            logger.info("Loading scaler...")
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
        else:
            logger.info("Warning: use_norm is True but scaler.pkl not found!")

    # 4. 加载模型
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

    model_path = os.path.join(args_p.checkpoint_dir, "best_model.pth")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 5. 遍历文件
    files = sorted([f for f in os.listdir(args_p.data_path) if f.endswith('.csv')])
    if not files:
        logger.info("No CSV files found!")
        return

    # 结果容器
    results_list = []

    logger.info(f"Found {len(files)} files. Starting evaluation...")

    for file_name in files:
        file_path = os.path.join(args_p.data_path, file_name)
        
        # 读取数据
        df = pd.read_csv(file_path)
        raw_values = df.iloc[:, 1:].values.astype(float) # 假设第0列是时间
        
        # 归一化输入
        if scaler:
            norm_values = scaler.transform(raw_values)
        else:
            norm_values = raw_values

        # 构造输入 Tensor
        # Seq_len=1 (取第一行历史), Pred_len=120 (取全量未来天气)
        x_hist = torch.tensor(norm_values[0:args.seq_len, -1:]).unsqueeze(0).float().to(device)
        x_ex_hist = torch.tensor(norm_values[0:args.seq_len, :-1]).unsqueeze(0).float().to(device)
        
        # 确保不会越界
        input_len = min(len(norm_values), args.pred_len)
        x_ex_fut = torch.tensor(norm_values[args.seq_len : args.seq_len + args.pred_len, :-1]).unsqueeze(0).float().to(device)
        x_stat = torch.zeros((1, args.static_channels)).float().to(device)

        # 推理
        with torch.no_grad():
            preds = model(x_hist, x_ex_hist, x_ex_fut, x_stat)
            preds_np = preds.cpu().numpy().reshape(-1)
            
        # 获取真实值 (原始量纲)
        targets_np = raw_values[args.seq_len : args.seq_len + args.pred_len, -1] 

        # 反归一化预测值
        if scaler:
            preds_np = scaler.inverse_transform_column(preds_np.reshape(-1, 1), -1).flatten()
        
        # 物理约束
        preds_np[preds_np < 0] = 0

        # --- 核心指标计算 ---
        
        # 1. 总电量 (kWh) = 功率累加 * 6小时
        total_act_energy = np.sum(targets_np) * TIME_STEP_HOURS
        total_pred_energy = np.sum(preds_np) * TIME_STEP_HOURS
        
        # 2. 电量偏差率 (Deviation Rate)
        # 公式: (真实 - 预测) / 真实
        if total_act_energy == 0:
            deviation_rate = 0.0 # 避免除以0
        else:
            deviation_rate = (total_act_energy - total_pred_energy) / total_act_energy
            
        # 转换为百分比
        dev_pct = deviation_rate * 100
        
        # 3. 准确率 (用于展示)
        # 这里定义 准确率 = 1 - |偏差率|
        accuracy = (1 - abs(deviation_rate)) * 100
        
        # 记录
        date_label = file_name.replace('.csv', '')
        results_list.append({
            'date': date_label,
            'act_energy': total_act_energy,
            'pred_energy': total_pred_energy,
            'deviation_pct': dev_pct,
            'accuracy': accuracy
        })
        
        logger.info(f"[{date_label}] Act: {total_act_energy:.0f} | Pred: {total_pred_energy:.0f} | Dev: {dev_pct:.2f}% | Acc: {accuracy:.2f}%")

    # ================= 6. 汇总与绘图 =================
    
    # 转换为 DataFrame 方便计算
    res_df = pd.DataFrame(results_list)
    
    # 计算平均准确率 (均值)
    avg_acc = res_df['accuracy'].mean()
    avg_dev = res_df['deviation_pct'].mean()
    
    logger.info(f"\n{'='*20}")
    logger.info(f"平均电量准确率 (1-|Dev|): {avg_acc:.2f}%")
    logger.info(f"平均偏差率 (Mean Deviation): {avg_dev:.2f}%")
    logger.info(f"{'='*20}")
    
    # 保存结果 CSV 到子文件夹
    csv_save_path = os.path.join(output_dir, "energy_evaluation_details.csv")
    res_df.to_csv(csv_save_path, index=False)
    logger.info(f"详细数据已保存: {csv_save_path}")

    # --- 绘图 ---
    plt.figure(figsize=(24, 12)) # 加宽画板
    
    dates = res_df['date']
    x = np.arange(len(dates))
    width = 0.4

    # 绘制电量柱状图
    plt.bar(x - width/2, res_df['act_energy'], width, label='Actual Energy (kWh)', color='#2ca02c', alpha=0.9)
    plt.bar(x + width/2, res_df['pred_energy'], width, label='Predicted Energy (kWh)', color='#d62728', alpha=0.9)

    # 添加准确率曲线 (双轴)
    ax2 = plt.gca().twinx()
    ax2.plot(x, res_df['accuracy'], color='blue', marker='o', linestyle='-', linewidth=2, label='Accuracy (1-|Dev|)')
    ax2.set_ylabel('Accuracy (%)', color='blue', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='blue')
    ax2.set_ylim(0, 110) # 限制0-110以便观察
    
    # 标注平均准确率线
    ax2.axhline(y=avg_acc, color='navy', linestyle='--', alpha=0.7, label=f'Avg Acc: {avg_acc:.2f}%')

    # 设置标签
    plt.title(f"Energy Forecast Evaluation (46 Days)\nAvg Accuracy: {avg_acc:.2f}% | Avg Deviation: {avg_dev:.2f}%", fontsize=16)
    plt.gca().set_xlabel('Report Date', fontsize=12)
    plt.gca().set_ylabel(f'Total Energy (kWh) [Step={TIME_STEP_HOURS}h]', fontsize=12)
    
    plt.xticks(x, dates, rotation=90, fontsize=10)
    
    # 合并图例
    lines, labels = plt.gca().get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left')
    
    plt.grid(True, axis='x', alpha=0.3)
    
    img_save_path = os.path.join(output_dir, "energy_bar_chart.png")
    plt.tight_layout()
    plt.savefig(img_save_path)
    plt.close()
    
    logger.info(f"对比图已保存: {img_save_path}")

if __name__ == '__main__':
    run_evaluation()