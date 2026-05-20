"""
Layer Normalization 实现
LayerNorm 对每个样本的最后一个维度进行归一化，不依赖 batch 维度统计量。
这是 Transformer 架构中的标准归一化方式。
"""
import torch
import torch.nn as nn
import math


class LayerNorm(nn.Module):
    """
    自定义 LayerNorm 实现
    
    归一化公式：
        y = (x - mean) / sqrt(var + ε) * γ + β
    
    其中：
        - mean 和 var 是对最后一个维度计算的均值和方差
        - ε (epsilon) 防止除零，典型值为 1e-6
        - γ (gamma) 和 β (beta) 是可学习的 scale 和 bias
    
    Args:
        d_model: 输入的最后一个维度大小
        eps: ε 参数，防止方差为 0 时除零
    """
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        # 初始化可训练参数
        self.gamma = nn.Parameter(torch.ones(d_model))  # scale 参数，初始化为 1
        self.beta = nn.Parameter(torch.zeros(d_model))   # bias 参数，初始化为 0
        self.eps = eps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状 [batch, seq_len, d_model]
            
        Returns:
            归一化后的张量，形状与输入相同
            
        关键点：
            - 在最后一个维度（d_model）上计算均值和方差
            - 对每个样本独立计算（不跨 batch）
            - 对每个序列位置独立计算（不跨 seq_len）
        """
        # 计算最后一个维度的均值：keepdim=True 保持维度便于广播
        mean = x.mean(dim=-1, keepdim=True)
        # 计算最后一个维度的方差：unbiased=False 表示使用总体方差（除以 n）
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        # 归一化：(x - mean) / sqrt(var + eps)
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)
        # 应用可学习的 scale (γ) 和 bias (β)
        return self.gamma * x_normalized + self.beta


class RMSNorm(nn.Module):
    """
    RMSNorm (Root Mean Square Layer Normalization)
    移除均值 centering，只使用 RMS 作为归一化依据。
    在 LLaMA 等模型中使用，据称训练更稳定且效率更高。
    
    公式：y = x / RMS(x) * γ
    其中 RMS(x) = sqrt(mean(x^2) + ε)
    """
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.eps = eps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 计算 RMS：sqrt(mean(x^2) + eps)
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.gamma


def test_layernorm():
    """验证 LayerNorm 实现"""
    batch_size, seq_len, d_model = 2, 4, 8
    
    # 随机输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 使用自定义实现
    ln = LayerNorm(d_model)
    y_custom = ln(x)
    
    # 使用 PyTorch 内置实现对比
    ln_torch = nn.LayerNorm(d_model, elementwise_affine=False)
    y_torch = ln_torch(x)
    
    # 验证归一化效果：均值应接近 0，方差应接近 1
    mean_custom = y_custom.mean(dim=-1).abs().max().item()
    var_custom = y_custom.var(dim=-1).mean().item()
    
    print(f"自定义 LayerNorm - 均值最大值: {mean_custom:.6f}")
    print(f"自定义 LayerNorm - 方差均值: {var_custom:.6f}")
    print(f"期望均值接近 0，方差接近 1")
    
    return mean_custom < 1e-5 and abs(var_custom - 1.0) < 0.1


if __name__ == "__main__":
    print("测试 LayerNorm 实现...")
    success = test_layernorm()
    print(f"测试{'通过' if success else '失败'}")