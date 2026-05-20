"""
Transformer 编码器层实现
整合残差连接、LayerNorm、注意力机制和 FFN，组成完整的编码器层。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    多头自注意力机制
    
    这是 Transformer 的核心组件，但在本课程中我们主要关注残差、Norm 和 FFN。
    因此这里提供一个简化版本，专注于架构组装。
    
    详细实现可参考后续课程。
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Q, K, V 投影
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor = None
    ) -> torch.Tensor:
        batch_size = query.size(0)
        
        # 线性投影并分头
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 缩放点积注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 注意力输出
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        return self.W_o(context)


class TransformerEncoderLayer(nn.Module):
    """
    Transformer 编码器层
    
    标准布局（Pre-Norm）：
        x → [Norm → Attention → Residual] → [Norm → FFN → Residual] → output
    
    这种布局在现代 Transformer 中更常用，因为：
    1. 训练更稳定，特别是在深层网络中
    2. 允许更深的网络堆叠
    3. 梯度流动更顺畅
    
    Args:
        d_model: 模型维度
        num_heads: 注意力头数
        d_ff: FFN 内部维度（升维后的维度）
        dropout: dropout 概率
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        d_ff: int = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if d_ff is None:
            d_ff = d_model * 4
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        
        # 注意力子层
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # TODO: 实现 Pre-Norm 布局的残差连接（参考 src/residual.py）
        # 提示：需要 LayerNorm + 子层 + 残差相加
        self.norm1 = None  # 替换为你的 LayerNorm 实现（可使用 nn.LayerNorm）
        self.dropout1 = nn.Dropout(dropout)
        
        # FFN 子层
        from .ffn import FeedForward
        self.ffn = FeedForward(d_model, d_ff, activation="gelu", dropout=dropout)
        
        # TODO: 实现 FFN 部分的 Pre-Norm 布局
        self.norm2 = None  # 替换为你的 LayerNorm 实现
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状 [batch, seq_len, d_model]
            mask: 注意力掩码，形状 [batch, 1, seq_len, seq_len]
            
        Returns:
            输出张量，形状 [batch, seq_len, d_model]
        """
        # Pre-Norm 布局：先归一化，再通过子层
        # 注意力子层（包含残差连接）
        # TODO: 实现注意力子层的 Pre-Norm 布局
        # 1. 对 x 进行 LayerNorm
        # 2. 计算自注意力（q=k=v=x）
        # 3. 应用 dropout
        # 4. 与原始 x 相加（残差连接）
        attn_out = x
        
        # FFN 子层（包含残差连接）
        # TODO: 实现 FFN 子层的 Pre-Norm 布局
        # 1. 对注意力输出进行 LayerNorm
        # 2. 通过 FFN
        # 3. 应用 dropout
        # 4. 与注意力输出相加（残差连接）
        ffn_out = attn_out
        
        return ffn_out  # 替换为实际实现


def test_transformer_layer():
    """验证 Transformer 编码器层"""
    batch_size, seq_len, d_model = 2, 10, 64
    num_heads = 8
    
    x = torch.randn(batch_size, seq_len, d_model)
    
    layer = TransformerEncoderLayer(d_model, num_heads)
    y = layer(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    print(f"输出维度正确: {y.shape == x.shape}")
    
    # 验证梯度流动
    loss = y.sum()
    loss.backward()
    
    # 检查是否有梯度
    has_grad = all(p.grad is not None for p in layer.parameters() if p.requires_grad)
    print(f"梯度流动正常: {has_grad}")
    
    return y.shape == x.shape and has_grad


if __name__ == "__main__":
    print("测试 Transformer 编码器层...")
    success = test_transformer_layer()
    print(f"测试{'通过' if success else '失败'}")