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
        
        # TODO: 实现 FFN 的两个线性层
        # 提示：第一个 Linear 从 d_model 升维到 d_ff
        #       第二个 Linear 从 d_ff 降维回 d_model
        self.linear1 = None  # 替换为 nn.Linear(d_model, d_ff)
        self.linear2 = None  # 替换为 nn.Linear(d_ff, d_model)
        
        # TODO: 选择激活函数
        # 提示：activation='relu' 使用 F.relu，activation='gelu' 使用 F.gelu
        self.activation = None  # 替换为实际激活函数
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状 [batch, seq_len, d_model]
            
        Returns:
            输出张量，形状 [batch, seq_len, d_model]
        """
        # TODO: 实现 FFN 前向传播
        # 1. 通过第一个线性层（升维）
        # 2. 应用激活函数
        # 3. 应用 dropout
        # 4. 通过第二个线性层（降维）
        
        return x  # 替换为实际实现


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