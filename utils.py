import os
import sys
import logging
import torch
import numpy as np

class Logger:
    """
    简单的日志记录器，同时输出到控制台和文件。
    """
    def __init__(self, log_path):
        self.logger = logging.getLogger('TrainLogger')
        self.logger.setLevel(logging.INFO)
        
        # 避免重复添加handler
        if not self.logger.handlers:
            # 文件输出
            file_handler = logging.FileHandler(log_path, mode='w')
            file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
            self.logger.addHandler(file_handler)
            
            # 控制台输出
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(logging.Formatter('%(message)s'))
            self.logger.addHandler(console_handler)

    def info(self, msg):
        self.logger.info(msg)

class StandardScaler:
    """
    标准缩放器 (Mean-Std Normalization)
    """
    def __init__(self):
        self.mean = 0.
        self.std = 1.
    
    def fit(self, data):
        """计算均值和标准差"""
        # data shape: [Sample, Channel] or [Sample, Seq_Len, Channel]
        # 这里假设输入是 2D [Time, Features]
        self.mean = np.mean(data, axis=0)
        self.std = np.std(data, axis=0)
        return self

    def transform(self, data):
        """应用标准化"""
        mask = (self.std == 0)
        self.std[mask] = 1 # 避免除以0
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        """反标准化"""
        return (data * self.std) + self.mean
    
    def inverse_transform_column(self, data, col_index):
        """
        仅对某一列进行反标准化
        Args:
            data: shape [Batch, Seq_Len, 1] 或者 [Batch, 1]
            col_index: 原始数据中该列的索引
        """
        mean = self.mean[col_index]
        std = self.std[col_index]
        return (data * std) + mean

class EarlyStopping:
    """
    早停机制，当验证集 loss 不再下降时停止训练并保存最佳模型。
    """
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pth', trace_func=print):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss