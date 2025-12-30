import torch
import torch.nn as nn

class LossFactory:
    """
    Loss 工厂类：用于管理和生成各种损失函数。
    在此处添加新的 Loss 逻辑即可。
    """
    
    @staticmethod
    def get_loss(loss_name):
        """
        根据名称获取 Loss 实例
        """
        name = loss_name.lower().strip()
        
        # 1. 标准 PyTorch Loss
        if name == 'mse':
            return nn.MSELoss()
        
        elif name in ['mae', 'l1']:
            return nn.L1Loss()
        
        elif name == 'huber':
            # Huber Loss 对异常值不敏感，适合噪声大的数据
            return nn.HuberLoss(delta=1.0)
            
        elif name == 'smooth_l1':
            return nn.SmoothL1Loss()
        
        # 2. 自定义 Loss (示例)
        elif name == 'mixed':
            return MixedLoss(alpha=0.5)
            
        else:
            raise ValueError(f"不支持的 Loss 类型: {loss_name}. 请在 losses.py 中添加定义。")

# 在下方自定义 Loss 类


class MixedLoss(nn.Module):
    """
    示例：混合 MSE 和 MAE 的 Loss
    Loss = alpha * MSE + (1 - alpha) * MAE
    """
    def __init__(self, alpha=0.5):
        super(MixedLoss, self).__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()

    def forward(self, pred, target):
        return self.alpha * self.mse(pred, target) + (1 - self.alpha) * self.mae(pred, target)