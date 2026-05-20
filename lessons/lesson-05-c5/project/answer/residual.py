"""
残差连接模块 (Residual Connection)
残差连接的核心思想：output = x + sublayer(x)
这种设计保证了梯度能够直接流回网络浅层，有效缓解梯度消失问题。
"""
import torch
import torch.nn as nn


class ResidualConnection(nn.Module):
    """
    残差连接包装器（Pre-Norm 布局）
    
    Pre-Norm 布局：先 LayerNorm，再通过子层，然后残差相加
    公式：output = x + sublayer(Norm(x))
    
    这种布局的优势：
    1. 训练更稳定，深层网络也能有效收敛
    2. 梯度流动更顺畅
    3. 现代 Transformer（如 BERT、GPT）普遍采用
    
    Args:
        sublayer: 子层（如注意力或FFN）
        dropout: dropout 概率
    """
    def __init__(self, sublayer: nn.Module, dropout: float = 0.1):
        super().__init__()
        self.sublayer = sublayer
        self.norm = nn.LayerNorm(sublayer.hidden_size if hasattr(sublayer, 'hidden_size') else sublayer.d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：应用残差连接
        
        Args:
            x: 输入张量，形状 [batch, seq_len, d_model]
            
        Returns:
            输出张量，形状与输入相同
        """
        # Pre-Norm 布局：先归一化，再通过子层，最后残差相加
        return x + self.dropout(self.sublayer(self.norm(x)))


class ResidualConnectionPostNorm(nn.Module):
    """
    Post-Norm 残差连接（原版 Transformer 使用）
    先通过子层，再与输入相加，最后归一化
    
    公式：output = Norm(x + sublayer(x))
    
    注意：Post-Norm 在训练初期不稳定，深层网络中通常不如 Pre-Norm
    原版 Transformer 论文使用这种布局，但在现代模型中已较少使用。
    """
    def __init__(self, sublayer: nn.Module, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.sublayer = sublayer
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Post-Norm 布局：先残差，再归一化
        return self.norm(x + self.dropout(self.sublayer(x)))