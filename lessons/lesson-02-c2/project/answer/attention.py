"""
Multi-Head Self-Attention 实现（参考解答）
从零构建 Transformer 的核心注意力机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def create_qkv_projections(input_tensor, d_model, d_k):
    """
    Task 1: 实现 QKV 投影

    将输入张量通过三个独立的线性层，投影为 Query、Key、Value。
    每个投影矩阵 W 的形状为 (d_model, d_k)。

    参数：
        input_tensor: 输入张量，形状 (batch_size, seq_len, d_model)
        d_model: 输入/输出的维度
        d_k: Q/K/V 的每个头的维度

    返回：
        Q, K, V: 形状均为 (batch_size, seq_len, d_k)

    提示：
        - 创建三个线性层 W_q, W_k, W_v
        - 使用 nn.Linear(d_model, d_k)
        - 分别对 input_tensor 应用线性变换
    """
    # 创建三个独立的投影矩阵
    W_q = nn.Linear(d_model, d_k, bias=False)
    W_k = nn.Linear(d_model, d_k, bias=False)
    W_v = nn.Linear(d_model, d_k, bias=False)

    # 对输入进行投影
    Q = W_q(input_tensor)
    K = W_k(input_tensor)
    V = W_v(input_tensor)

    return Q, K, V


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Task 2: 实现 Scaled Dot-Product Attention

    注意力计算公式：Attention(Q,K,V) = softmax(QK^T / √dk) V

    参数：
        Q: Query 向量，形状 (batch, seq_len, d_k) 或 (batch, num_heads, seq_len, d_k)
        K: Key 向量，形状 (batch, seq_len, d_k) 或 (batch, num_heads, seq_len, d_k)
        V: Value 向量，形状 (batch, seq_len, d_k) 或 (batch, num_heads, seq_len, d_k)
        mask: 可选，形状 (batch, seq_len, seq_len)，需要屏蔽的位置为 True

    返回：
        output: 注意力输出，形状与 Q 的前三维相同
        attention_weights: softmax 后的注意力权重

    提示：
        1. 计算 QK^T（注意转置位置）
        2. 缩放：scores / √dk
        3. 如果有 mask，在 softmax 前将 mask 位置设为 -inf
        4. softmax 得到注意力权重
        5. 加权求和：weights @ V
    """
    d_k = Q.shape[-1]

    # 计算 Q @ K^T
    # scores 形状: (batch, seq_len, seq_len) 或 (batch, num_heads, seq_len, seq_len)
    scores = torch.matmul(Q, K.transpose(-2, -1))

    # 缩放：使用 sqrt(d_k) 进行缩放，防止点积过大
    scores_scaled = scores / math.sqrt(d_k)

    # 应用 mask（可选）
    if mask is not None:
        scores_scaled = scores_scaled.masked_fill(mask, float('-inf'))

    # 使用 softmax 将分数转换为概率
    attention_weights = F.softmax(scores_scaled, dim=-1)

    # 加权求和
    output = torch.matmul(attention_weights, V)

    return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Task 3: 实现 Multi-Head Attention

    多头注意力将 d_model 维的输入分成 num_heads 个头并行处理，
    每个头关注不同类型的相关性，最后拼接所有头的输出。
    """

    def __init__(self, d_model, num_heads):
        """
        初始化多头注意力层

        参数：
            d_model: 模型的隐藏维度
            num_heads: 注意力头数量，d_model 必须能被 num_heads 整除
        """
        super().__init__()
        assert d_model % num_heads == 0, f"d_model {d_model} 必须能被 num_heads {num_heads} 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 定义 QKV 投影层
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        # 输出投影，将拼接后的结果映射回 d_model
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def split_heads(self, x, batch_size):
        """
        将张量分割成多个头
        输入形状: (batch, seq_len, d_model)
        输出形状: (batch, num_heads, seq_len, d_k)
        """
        # view: (batch, seq_len, d_model) -> (batch, seq_len, num_heads, d_k)
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        # transpose: (batch, seq_len, num_heads, d_k) -> (batch, num_heads, seq_len, d_k)
        x = x.transpose(1, 2)
        return x

    def forward(self, query, key, value, mask=None):
        """
        前向传播

        参数：
            query: 查询张量 (batch, seq_len, d_model)
            key: 键张量 (batch, seq_len, d_model)
            value: 值张量 (batch, seq_len, d_model)
            mask: 可选，注意力 mask

        返回：
            output: 多头注意力的输出 (batch, seq_len, d_model)
            attention_weights: 注意力权重 (batch, num_heads, seq_len, seq_len)
        """
        batch_size = query.shape[0]

        # QKV 投影
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 分割成多个头
        Q = self.split_heads(Q, batch_size)
        K = self.split_heads(K, batch_size)
        V = self.split_heads(V, batch_size)

        # 计算 Scaled Dot-Product Attention
        output, attention_weights = scaled_dot_product_attention(Q, K, V, mask)

        # 将多个头拼接回去
        # attention_output 形状: (batch, num_heads, seq_len, d_k)
        # 转换回 (batch, seq_len, d_model)
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, -1, self.d_model)

        # 输出投影
        output = self.W_o(output)

        return output, attention_weights


def test_qkv_projection():
    """测试 QKV 投影是否正确"""
    print("\n" + "="*50)
    print("测试 1: QKV 投影")
    print("="*50)

    batch_size, seq_len, d_model, d_k = 2, 5, 512, 64
    x = torch.randn(batch_size, seq_len, d_model)

    Q, K, V = create_qkv_projections(x, d_model, d_k)

    print(f"输入形状: {x.shape}")
    print(f"Q 形状: {Q.shape}, 期望: ({batch_size}, {seq_len}, {d_k})")
    print(f"K 形状: {K.shape}, 期望: ({batch_size}, {seq_len}, {d_k})")
    print(f"V 形状: {V.shape}, 期望: ({batch_size}, {seq_len}, {d_k})")

    assert Q.shape == (batch_size, seq_len, d_k), "Q 形状错误"
    assert K.shape == (batch_size, seq_len, d_k), "K 形状错误"
    assert V.shape == (batch_size, seq_len, d_k), "V 形状错误"
    print("✅ QKV 投影测试通过")


def test_scaled_attention():
    """测试 Scaled Dot-Product Attention"""
    print("\n" + "="*50)
    print("测试 2: Scaled Dot-Product Attention")
    print("="*50)

    batch_size, seq_len, d_k = 2, 5, 64
    Q = torch.randn(batch_size, seq_len, d_k)
    K = torch.randn(batch_size, seq_len, d_k)
    V = torch.randn(batch_size, seq_len, d_k)

    output, attention_weights = scaled_dot_product_attention(Q, K, V)

    print(f"输出形状: {output.shape}, 期望: ({batch_size}, {seq_len}, {d_k})")
    print(f"注意力权重形状: {attention_weights.shape}")

    # 检查注意力权重的性质
    print(f"注意力权重范围: [{attention_weights.min():.4f}, {attention_weights.max():.4f}]")
    row_sum = attention_weights.sum(dim=-1)
    print(f"每行权重和（应接近1）: {row_sum[0]}")

    assert output.shape == (batch_size, seq_len, d_k), "输出形状错误"
    assert torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-5), "注意力权重和应为1"
    print("✅ Scaled Attention 测试通过")


def test_multi_head_attention():
    """测试 Multi-Head Attention"""
    print("\n" + "="*50)
    print("测试 3: Multi-Head Attention")
    print("="*50)

    batch_size, seq_len, d_model, num_heads = 2, 5, 512, 8
    x = torch.randn(batch_size, seq_len, d_model)

    mha = MultiHeadAttention(d_model, num_heads)
    output, attention_weights = mha(x, x, x)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}, 期望: ({batch_size}, {seq_len}, {d_model})")
    print(f"注意力权重形状: {attention_weights.shape}, 期望: ({batch_size}, {num_heads}, {seq_len}, {seq_len})")

    assert output.shape == (batch_size, seq_len, d_model), "输出形状错误"
    assert attention_weights.shape == (batch_size, num_heads, seq_len, seq_len), "注意力权重形状错误"
    print("✅ Multi-Head Attention 测试通过")


def demo_attention_pattern():
    """演示注意力模式的可解释性"""
    print("\n" + "="*50)
    print("演示: 简单序列的注意力模式")
    print("="*50)

    batch_size, d_model, num_heads = 1, 64, 4
    seq_len = 6

    # 简单序列：每个位置只关注自己
    x = torch.randn(batch_size, seq_len, d_model)

    mha = MultiHeadAttention(d_model, num_heads)
    output, attention_weights = mha(x, x, x)

    print(f"序列长度: {seq_len}")
    print(f"注意力头数: {num_heads}")
    print(f"\n每个头的注意力权重（第一个样本）:")
    for h in range(num_heads):
        print(f"\n  头 {h}:")
        weights = attention_weights[0, h].detach().numpy()
        print(f"    {weights.round(3)}")


if __name__ == "__main__":
    print("="*50)
    print("Multi-Head Self-Attention 测试")
    print("="*50)

    test_qkv_projection()
    test_scaled_attention()
    test_multi_head_attention()
    demo_attention_pattern()

    print("\n" + "="*50)
    print("✅ 所有测试完成！")
    print("="*50)