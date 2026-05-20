"""
Multi-Head Self-Attention 实现
从零构建 Transformer 的核心注意力机制

本文件包含三个主要组件：
1. QKV 投影：将输入映射为 Query、Key、Value
2. Scaled Dot-Product Attention：带缩放的点积注意力
3. Multi-Head Attention：多头注意力机制

运行方式：python src/attention.py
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
    # ========== TODO: 实现 QKV 投影 ==========
    # 创建三个独立的投影矩阵
    # W_q, W_k, W_v 形状均为 (d_model, d_k)

    # 你的代码：
    W_q = None  # TODO: 创建线性层
    W_k = None  # TODO: 创建线性层
    W_v = None  # TODO: 创建线性层

    # 对输入进行投影
    Q = None  # TODO: 调用 W_q
    K = None  # TODO: 调用 W_k
    V = None  # TODO: 调用 W_v

    # ========== TODO 结束 ==========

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

    # ========== TODO: 计算注意力分数 ==========
    # 计算 Q @ K^T
    # 提示：对于 4D 张量，使用 transpose(-2, -1) 进行最后两维转置

    scores = None  # TODO: 计算 Q @ K^T

    # ========== TODO: 缩放 ==========
    # 使用 sqrt(d_k) 进行缩放，防止点积过大

    scores_scaled = None  # TODO: 缩放

    # ========== TODO: 应用 mask（可选）==========
    # 如果传入 mask，将被 mask 的位置设为 -inf

    if mask is not None:
        # 你的代码：使用 masked_fill

        pass

    # ========== TODO: 计算注意力权重并加权求和 ==========
    # 使用 softmax 将分数转换为概率
    attention_weights = None  # TODO: softmax

    # 加权求和
    output = None  # TODO: attention_weights @ V

    # ========== TODO 结束 ==========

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

        # ========== TODO: 定义 QKV 投影层 ==========
        # 创建三个线性层，将 d_model 映射到 d_k（每个头）
        # 注意：这里不需要在 __init__ 中创建完整的 QKV 投影
        # 我们在 forward 中使用同一个输入 X 来投影

        self.W_q = None  # TODO: nn.Linear(d_model, d_model) 或 (d_model, d_k * num_heads)
        self.W_k = None  # TODO
        self.W_v = None  # TODO
        self.W_o = None  # TODO: 输出投影，将拼接后的结果映射回 d_model

        # ========== TODO 结束 ==========

    def split_heads(self, x, batch_size):
        """
        将张量分割成多个头
        输入形状: (batch, seq_len, d_model)
        输出形状: (batch, num_heads, seq_len, d_k)
        """
        # ========== TODO: 实现头的分割 ==========
        # 使用 view 将 (batch, seq_len, d_model) 变为 (batch, seq_len, num_heads, d_k)
        # 然后使用 transpose 将 num_heads 维度移到第二维

        x = None  # TODO: reshape

        # ========== TODO 结束 ==========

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

        # ========== TODO: QKV 投影 ==========
        # 使用三个线性层投影

        Q = None  # TODO: self.W_q(query)
        K = None  # TODO: self.W_k(key)
        V = None  # TODO: self.W_v(value)

        # ========== TODO: 分割成多个头 ==========
        # 调用 split_heads 函数

        Q = None  # TODO: self.split_heads(Q, batch_size)
        K = None  # TODO: self.split_heads(K, batch_size)
        V = None  # TODO: self.split_heads(V, batch_size)

        # ========== TODO: 计算 Scaled Dot-Product Attention ==========
        # 调用 scaled_dot_product_attention 函数
        # 注意：函数需要处理 (batch, num_heads, seq_len, d_k) 形状的张量

        # 你的代码

        # ========== TODO 结束 ==========

        # 将多个头拼接回去
        # attention_output 形状: (batch, num_heads, seq_len, d_k)
        # 需要转换为 (batch, seq_len, d_model)

        # ========== TODO: 拼接多头 ==========
        # 1. 转置: (batch, seq_len, num_heads, d_k)
        # 2. 重塑: (batch, seq_len, d_model)

        # 你的代码

        # ========== TODO: 输出投影 ==========
        # 使用 W_o 投影回 d_model

        output = None  # TODO: self.W_o(combined)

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