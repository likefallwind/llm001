"""
残差连接模块 (Residual Connection)
残差连接的核心思想：output = x + sublayer(x)
这种设计保证了梯度能够直接流回网络浅层，有效缓解梯度消失问题。
"""
import torch
import torch.nn as nn


class ResidualConnection(nn.Module):
    """
    残差连接包装器
    
    Args:
        sublayer: 子层（如注意力或FFN）
        dropout: dropout 概率
    """
    def __init__(self, sublayer: nn.Module, dropout: float = 0.1):
        super().__init__()
        self.sublayer = sublayer
        self.dropout = nn.Dropout(dropout)
        # TODO: 实现 LayerNorm 归一化（Pre-Norm 布局）
        # 提示：需要学习可训练的 scale 和 bias 参数
        self.norm = None  # 替换为你的 LayerNorm 实现
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：应用残差连接
        
        Args:
            x: 输入张量，形状 [batch, seq_len, d_model]
            
        Returns:
            输出张量，形状与输入相同
        """
        # TODO: 实现残差连接逻辑
        # 1. 对输入 x 进行归一化
        # 2. 通过子层 sublayer 处理
        # 3. 应用 dropout
        # 4. 与原始输入 x 相加（残差连接）
        
        return x  # 替换为实际实现


class ResidualConnectionPostNorm(nn.Module):
    """
    Post-Norm 残差连接（原版 Transformer 使用）
    先通过子层，再与输入相加，最后归一化
    
    注意：Post-Norm 在训练初期不稳定，深层网络中通常不如 Pre-Norm
    """
    def __init__(self, sublayer: nn.Module, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.sublayer = sublayer
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Post-Norm 布局：先残差，再归一化
        # 注意：这种布局在输出处没有残差分支
        return self.norm(x + self.dropout(self.sublayer(x)))