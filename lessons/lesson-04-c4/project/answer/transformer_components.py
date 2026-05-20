"""
Transformer 核心组件实现 - 参考答案

本文件包含完整实现，供参考学习
"""

import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):
    """
    多头注意力模块
    
    原理：将 Q、K、V 分别投影到 h 个子空间，并行计算注意力后拼接
    
    参数:
        d_model: 模型维度（embed_dim）
        num_heads: 注意力头数量
        dropout: Dropout 概率
    """
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度
        self.scale = math.sqrt(self.d_k)
        
        # 线性变换层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def split_heads(self, x, batch_size):
        """
        将张量分割为多个注意力头
        
        输入形状: (batch, seq_len, d_model)
        输出形状: (batch, num_heads, seq_len, d_k)
        """
        # 将 (batch, seq_len, d_model) 重塑为 (batch, seq_len, num_heads, d_k)
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        # 调整维度顺序: (batch, seq_len, num_heads, d_k) -> (batch, num_heads, seq_len, d_k)
        return x.permute(0, 2, 1, 3)
    
    def merge_heads(self, x, batch_size):
        """
        将多个注意力头合并回原始形状
        
        输入形状: (batch, num_heads, seq_len, d_k)
        输出形状: (batch, seq_len, d_model)
        """
        # 调整维度顺序: (batch, num_heads, seq_len, d_k) -> (batch, seq_len, num_heads, d_k)
        x = x.permute(0, 2, 1, 3).contiguous()
        # 合并多头: (batch, seq_len, d_model)
        return x.view(batch_size, -1, self.d_model)
    
    def forward(self, query, key, value, mask=None):
        """
        前向传播
        
        参数:
            query: (batch, seq_len_q, d_model)
            key: (batch, seq_len_k, d_model)
            value: (batch, seq_len_v, d_model)
            mask: 可选的注意力掩码
        
        返回:
            output: (batch, seq_len_q, d_model)
            attention_weights: (batch, num_heads, seq_len_q, seq_len_k)
        """
        batch_size = query.size(0)
        
        # Q/K/V 投影
        q = self.split_heads(self.W_q(query), batch_size)  # (batch, num_heads, seq_len, d_k)
        k = self.split_heads(self.W_k(key), batch_size)
        v = self.split_heads(self.W_v(value), batch_size)
        
        # 计算注意力分数
        # QK^T: (batch, num_heads, seq_len_q, d_k) @ (batch, num_heads, d_k, seq_len_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        
        # 应用掩码
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax 得到注意力权重
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 加权求和
        context = torch.matmul(attention_weights, v)
        
        # 合并多头并输出投影
        output = self.merge_heads(context, batch_size)
        output = self.W_o(output)
        
        return output, attention_weights


class CausalMask:
    """
    因果掩码生成器
    
    作用：确保序列中第 i 个位置只能看到第 0 到 i 个 token
    实现：下三角矩阵，对角线及以下为 True（可 attend），以上为 False（不可见）
    """
    
    @staticmethod
    def create_causal_mask(seq_len, device='cpu'):
        """
        创建因果掩码
        
        返回形状: (seq_len, seq_len)
        返回值: 下三角为 True（可 attend），上三角为 False
        """
        # 方法1：使用 tril 创建下三角矩阵，然后转换为布尔值
        # torch.tril 返回下三角部分，1 表示保留（True），0 表示填充（False）
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
        return mask
    
    @staticmethod
    def create_causal_mask_batch(batch_size, seq_len, device='cpu'):
        """
        创建批量因果掩码（用于多头注意力）
        
        返回形状: (batch_size, 1, seq_len, seq_len)
        这样可以在注意力计算时自动广播
        """
        mask = CausalMask.create_causal_mask(seq_len, device)
        return mask.unsqueeze(0).expand(batch_size, -1, -1, -1)


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal 绝对位置编码
    
    原理：使用不同频率的正弦余弦函数编码位置
    PE(pos, 2i) = sin(pos / 10000^(2i/d))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
    
    优势：可以处理任意长度的序列，外推性好
    """
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵
        pe = self._create_positional_encoding(max_len, d_model)
        self.register_buffer('pe', pe)  # 保存为 buffer，不参与梯度计算
    
    def _create_positional_encoding(self, max_len, d_model):
        """
        创建位置编码矩阵
        
        返回形状: (1, max_len, d_model)
        """
        # 创建位置索引：0, 1, 2, ..., max_len-1
        # 形状: (max_len, 1)
        position = torch.arange(max_len).unsqueeze(1)
        
        # 创建维度索引：0, 1, 2, ..., d_model-1
        # 形状: (1, d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        # 计算位置编码
        # PE[:, pos, 2i] = sin(pos / 10000^(2i/d))
        # PE[:, pos, 2i+1] = cos(pos / 10000^(2i/d))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        
        return pe
    
    def forward(self, x):
        """
        前向传播
        
        参数:
            x: (batch, seq_len, d_model)
        
        返回:
            x + positional_encoding: 加上位置编码后的输入
        """
        seq_len = x.size(1)
        # 自动扩展以适应实际序列长度
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class RotaryPositionalEncoding(nn.Module):
    """
    RoPE（旋转位置编码）
    
    原理：通过旋转矩阵对 Q/K 进行编码，使其具有相对位置特性
    核心思想：在相邻的两个维度上应用旋转，旋转角度与位置成正比
    
    优势：
    1. 具有相对位置编码的特性
    2. 计算高效，无需额外的位置嵌入
    3. 长文本外推性好（通过调整 base 参数）
    """
    
    def __init__(self, d_model, base=10000):
        super().__init__()
        self.d_model = d_model
        self.base = base
        
        # 预计算 cos 和 sin 缓存
        self.register_buffer('cos_cache', self._compute_cos_sin_cache(base)[0])
        self.register_buffer('sin_cache', self._compute_cos_sin_cache(base)[1])
    
    def _compute_cos_sin_cache(self, base):
        """
        预计算 cos 和 sin 缓存
        
        返回:
            cos_cache: (max_len, d_model/2)
            sin_cache: (max_len, d_model/2)
        """
        max_len = 5000
        # 计算 theta_i = base^(-2i/d), i = 0, 1, ..., d/2-1
        # 这决定了旋转的频率
        theta = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float) * 
            (-math.log(base) / self.d_model)
        )
        
        # 创建位置索引
        positions = torch.arange(max_len, dtype=torch.float)
        
        # 计算 angle = position * theta
        # 形状: (max_len, d_model/2)
        angles = positions.unsqueeze(1) * theta.unsqueeze(0)
        
        # 计算缓存
        cos_cache = torch.cos(angles)
        sin_cache = torch.sin(angles)
        
        return cos_cache, sin_cache
    
    def rotate_half(self, x):
        """
        将张量后半部分旋转到前半部分的负值
        
        输入: (..., seq_len, d_k)
        输出: (..., seq_len, d_k)
        
        对于维度 [x_0, x_1, x_2, x_3, ..., x_{d-2}, x_{d-1}]
        变为 [-x_{d-1}, -x_{d-2}, ..., -x_1, -x_0] 的交错形式
        
        这是旋转矩阵 [[cos, -sin], [sin, cos]] 的高效实现
        """
        # 将张量按最后一个维度分成前半和后半
        x1 = x[..., :x.shape[-1] // 2]      # 前半
        x2 = x[..., x.shape[-1] // 2:]      # 后半
        # 通过 concatenate 重组：[x1_0, x2_0, x1_1, x2_1, ...]
        # 然后后半取负：[x1_0, -x2_0, x1_1, -x2_1, ...]
        return torch.cat([-x2, x1], dim=-1)
    
    def forward(self, q, k, position_ids=None):
        """
        应用 RoPE 旋转编码
        
        参数:
            q: Query 张量 (batch, num_heads, seq_len, d_k)
            k: Key 张量 (batch, num_heads, seq_len, d_k)
            position_ids: 位置索引 (batch, seq_len)
        
        返回:
            q_rotated: 旋转后的 Query
            k_rotated: 旋转后的 Key
        """
        batch_size, num_heads, seq_len, d_k = q.shape
        
        # 获取 cos 和 sin（按位置索引）
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=q.device)
        
        # 从缓存中获取 cos 和 sin
        # cos/sin_cache 形状: (max_len, d_k/2)
        # position_ids 形状: (batch, seq_len)
        cos = self.cos_cache[position_ids]  # (batch, seq_len, d_k/2)
        sin = self.sin_cache[position_ids]  # (batch, seq_len, d_k/2)
        
        # 为多头广播扩展维度
        cos = cos.unsqueeze(1)  # (batch, 1, seq_len, d_k/2)
        sin = sin.unsqueeze(1)  # (batch, 1, seq_len, d_k/2)
        
        # 应用旋转：q_rot = q * cos + rotate_half(q) * sin
        # 这是旋转矩阵乘法的展开形式
        q_rotated = q * cos + self.rotate_half(q) * sin
        k_rotated = k * cos + self.rotate_half(k) * sin
        
        return q_rotated, k_rotated


def test_multi_head_attention():
    """测试多头注意力"""
    d_model = 512
    num_heads = 8
    batch_size = 2
    seq_len = 10
    
    mha = MultiHeadAttention(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)
    
    output, attn_weights = mha(x, x, x)
    
    assert output.shape == (batch_size, seq_len, d_model), f"输出形状错误: {output.shape}"
    assert attn_weights.shape == (batch_size, num_heads, seq_len, seq_len), f"注意力权重形状错误: {attn_weights.shape}"
    print("✓ MultiHeadAttention 测试通过")


def test_causal_mask():
    """测试因果掩码"""
    seq_len = 5
    mask = CausalMask.create_causal_mask(seq_len)
    
    # 检验下三角部分全为 True
    for i in range(seq_len):
        for j in range(seq_len):
            if j <= i:
                assert mask[i, j] == True, f"位置 ({i},{j}) 应为 True"
            else:
                assert mask[i, j] == False, f"位置 ({i},{j}) 应为 False"
    
    print("✓ 因果掩码测试通过")


def test_sinusoidal_encoding():
    """测试 Sinusoidal 位置编码"""
    d_model = 512
    max_len = 100
    
    pe = SinusoidalPositionalEncoding(d_model, max_len)
    x = torch.randn(2, 20, d_model)
    
    output = pe(x)
    
    assert output.shape == (2, 20, d_model), f"输出形状错误: {output.shape}"
    # 检查位置编码是否正确添加（输出 = 输入 + 位置编码）
    assert torch.allclose(output - x, pe.pe[:, :20, :], atol=1e-6), "位置编码未正确添加"
    
    print("✓ Sinusoidal 位置编码测试通过")


def test_rope():
    """测试 RoPE"""
    d_model = 512
    num_heads = 8
    batch_size = 2
    seq_len = 10
    d_k = d_model // num_heads
    
    rope = RotaryPositionalEncoding(d_model)
    q = torch.randn(batch_size, num_heads, seq_len, d_k)
    k = torch.randn(batch_size, num_heads, seq_len, d_k)
    
    q_rot, k_rot = rope(q, k)
    
    assert q_rot.shape == q.shape, f"Q 旋转后形状错误: {q_rot.shape}"
    assert k_rot.shape == k.shape, f"K 旋转后形状错误: {k_rot.shape}"
    
    print("✓ RoPE 测试通过")


if __name__ == "__main__":
    print("开始测试 Transformer 核心组件...\n")
    test_multi_head_attention()
    test_causal_mask()
    test_sinusoidal_encoding()
    test_rope()
    print("\n✅ 所有测试通过！")