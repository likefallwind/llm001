"""
前馈神经网络层 (Feed-Forward Network, FFN)
FFN 是 Transformer 中提供非线性表达能力的关键组件。
标准设计：升维 → 非线性激活 → 降维
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    """
    标准 FFN 实现
    
    架构：Linear(d_model → d_ff) → Activation → Dropout → Linear(d_ff → d_model)
    
    设计原理：
    - 升维 (d_model → d_ff)：扩展特征空间，允许更多非线性变换
    - 典型升维因子为 4，即 d_ff = d_model * 4
    - 非线性激活：引入非线性，常见使用 ReLU 或 GELU
    - 降维 (d_ff → d_model)：恢复原始维度，残差连接兼容
    
    Args:
        d_model: 模型维度（输入/输出维度）
        d_ff: FFN 内部维度（升维后的维度）
        activation: 激活函数类型，可选 'relu' 或 'gelu'
        dropout: dropout 概率
    """
    def __init__(
        self,
        d_model: int,
        d_ff: int = None,
        activation: str = "relu",
        dropout: float = 0.1
    ):
        super().__init__()
        
        if d_ff is None:
            d_ff = d_model * 4  # 默认升维因子为 4
        
        self.d_model = d_model
        self.d_ff = d_ff
        
        # 两个线性变换：升维 + 降维
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        
        # 激活函数选择
        if activation == "relu":
            self.activation = F.relu
        elif activation == "gelu":
            self.activation = F.gelu
        else:
            raise ValueError(f"未知的激活函数: {activation}")
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状 [batch, seq_len, d_model]
            
        Returns:
            输出张量，形状 [batch, seq_len, d_model]
        """
        # FFN 前向传播：升维 → 激活 → 降维
        x = self.linear1(x)      # [batch, seq_len, d_ff]
        x = self.activation(x)   # 非线性激活
        x = self.dropout(x)      # Dropout
        x = self.linear2(x)       # [batch, seq_len, d_model]
        return x


class SwiGLU(nn.Module):
    """
    SwiGLU 激活函数变体
    
    SwiGLU = SiLU(x) * sigmoid(W_gate(x))
    
    其中：
    - SiLU (Sigmoid Linear Unit) = x * sigmoid(x)，也叫 Swish
    - Gate 是一个独立的线性层产生的门控信号
    
    优势：
    - 门控机制允许模型自适应地决定信息流动
    - 在 LLaMA、Mistral 等模型中使用，效果优于 ReLU
    
    实现参考：https://arxiv.org/abs/2002.05202
    """
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        # 三个线性变换：W (门控前), W_gate (门控), W_up (升维)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU 公式：Down(SiLU(Gate(x)) * Up(x))
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        return self.w_down(gate * up)


def test_ffn():
    """验证 FFN 实现"""
    batch_size, seq_len, d_model = 2, 4, 16
    d_ff = d_model * 4
    
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 测试标准 FFN
    ffn = FeedForward(d_model, d_ff, activation="gelu")
    y = ffn(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    print(f"输出维度正确: {y.shape == x.shape}")
    
    # 测试 SwiGLU
    swiglu = SwiGLU(d_model, d_ff)
    y_swiglu = swiglu(x)
    print(f"SwiGLU 输出维度正确: {y_swiglu.shape == x.shape}")
    
    return y.shape == x.shape


if __name__ == "__main__":
    print("测试 FFN 实现...")
    success = test_ffn()
    print(f"测试{'通过' if success else '失败'}")