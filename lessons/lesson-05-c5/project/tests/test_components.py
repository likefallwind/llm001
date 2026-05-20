"""
测试用例：验证 Transformer 各组件的正确性
"""
import pytest
import torch
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.layernorm import LayerNorm
from src.ffn import FeedForward, SwiGLU


class TestLayerNorm:
    """测试 LayerNorm 实现"""
    
    def test_output_shape(self):
        """测试输出维度与输入维度一致"""
        d_model = 64
        batch_size = 4
        seq_len = 16
        
        ln = LayerNorm(d_model)
        x = torch.randn(batch_size, seq_len, d_model)
        y = ln(x)
        
        assert y.shape == x.shape, f"输出形状 {y.shape} 与输入形状 {x.shape} 不一致"
    
    def test_normalization(self):
        """测试归一化效果：均值接近 0，方差接近 1"""
        d_model = 32
        ln = LayerNorm(d_model)
        
        # 使用随机输入
        x = torch.randn(8, 4, d_model)
        y = ln(x)
        
        # 计算每个样本的均值和方差（最后一个维度）
        mean = y.mean(dim=-1)  # [batch, seq_len]
        var = y.var(dim=-1, unbiased=False)  # [batch, seq_len]
        
        # 均值应接近 0（考虑数值精度）
        assert mean.abs().max() < 1e-4, f"归一化后方差不为 1: {var.mean().item()}"
        # 方差应接近 1
        assert (var - 1.0).abs().max() < 0.1, f"归一化后方差不为 1: {var.mean().item()}"
    
    def test_trainable_params(self):
        """测试 LayerNorm 有可训练的 gamma 和 beta"""
        d_model = 16
        ln = LayerNorm(d_model)
        
        assert hasattr(ln, 'gamma'), "LayerNorm 缺少 gamma 参数"
        assert hasattr(ln, 'beta'), "LayerNorm 缺少 beta 参数"
        assert ln.gamma.requires_grad, "gamma 不是可训练的"
        assert ln.beta.requires_grad, "beta 不是可训练的"


class TestFeedForward:
    """测试 FFN 实现"""
    
    def test_output_shape(self):
        """测试 FFN 输出维度与输入维度一致"""
        d_model = 64
        d_ff = d_model * 4
        
        ffn = FeedForward(d_model, d_ff, activation="relu")
        x = torch.randn(4, 10, d_model)
        y = ffn(x)
        
        assert y.shape == x.shape, f"输出形状 {y.shape} 与输入形状 {x.shape} 不一致"
    
    def test_intermediate_dim(self):
        """测试升维是否正确"""
        d_model = 32
        d_ff = 128
        
        ffn = FeedForward(d_model, d_ff)
        x = torch.randn(2, 5, d_model)
        y = ffn(x)
        
        # 验证内部权重维度
        assert ffn.linear1.out_features == d_ff, f"第一个线性层输出维度应为 {d_ff}"
        assert ffn.linear2.in_features == d_ff, f"第二个线性层输入维度应为 {d_ff}"
    
    def test_swiglu_output(self):
        """测试 SwiGLU 输出维度"""
        d_model = 64
        d_ff = 256
        
        swiglu = SwiGLU(d_model, d_ff)
        x = torch.randn(4, 8, d_model)
        y = swiglu(x)
        
        assert y.shape == x.shape, f"SwiGLU 输出形状错误: {y.shape}"


class TestResidualConnection:
    """测试残差连接"""
    
    def test_dim_preservation(self):
        """测试残差连接保持维度不变"""
        from src.residual import ResidualConnection
        
        d_model = 64
        sublayer = torch.nn.Linear(d_model, d_model)
        residual = ResidualConnection(sublayer)
        
        x = torch.randn(4, 10, d_model)
        y = residual(x)
        
        assert y.shape == x.shape, f"残差连接后维度改变: {x.shape} -> {y.shape}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])