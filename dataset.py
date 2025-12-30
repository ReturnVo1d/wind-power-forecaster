import torch
from torch.utils.data import Dataset

class WindPowerDataset(Dataset):
    def __init__(self, data, seq_len, pred_len, static_channels, capacity):
        self.data = torch.FloatTensor(data)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.total_len = seq_len + pred_len
        self.static_channels = static_channels
        self.capacity = capacity

    def __len__(self):
        return len(self.data) - self.total_len

    def __getitem__(self, idx):
        window_start = idx
        window_end = idx + self.seq_len
        pred_end = window_end + self.pred_len
        
        # 数据切片逻辑：假设最后一列是OT，前面是外生变量
        x_hist = self.data[window_start:window_end, -1:] 
        x_extra_hist = self.data[window_start:window_end, :-1]
        x_extra_future = self.data[window_end:pred_end, :-1]
        y_true = self.data[window_end:pred_end, -1:]
        
        # 使用额定功率填充静态变量
        x_static = torch.full((self.static_channels,), self.capacity, dtype=torch.float32)
        
        return x_hist, x_extra_hist, x_extra_future, x_static, y_true