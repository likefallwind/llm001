"""
Transformer 核心组件测试脚本

用于验证实现是否正确
"""

from transformer_components import (
    MultiHeadAttention,
    CausalMask,
    SinusoidalPositionalEncoding,
    RotaryPositionalEncoding
)
import torch


def test_multi_head_attention():
    """测试多头注意力"""
    print("测试 Multi-Head Attention...")
    d_model = 512
    num_heads = 8
    batch_size = 2
    seq_len = 10
    
    mha = MultiHeadAttention(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)
    
    output, attn_weights = mha(x, x, x)
    
    # 验证输出形状
    assert output.shape == (batch_size, seq_len, d_model), f"输出形状错误: {output.shape}"
    assert attn_weights.shape == (batch_size, num_heads, seq_len, seq_len), f"注意力权重形状错误: {attn_weights.shape}"
    
    # 验证注意力权重和为 1
    attn_sum = attn_weights.sum(dim=-1)
    assert torch.allclose(attn_sum, torch.ones_like(attn_sum), atol=1e-5), "注意力权重和应为 1"
    
    print("  ✓ 输出形状正确")
    print("  ✓ 注意力权重和为 1")


def test_causal_mask():
    """测试因果掩码"""
    print("\n测试因果掩码...")
    seq_len = 5
    mask = CausalMask.create_causal_mask(seq_len)
    
    # 检验形状
    assert mask.shape == (seq_len, seq_len), f"掩码形状错误: {mask.shape}"
    
    # 检验下三角部分全为 True（可 attend）
    for i in range(seq_len):
        for j in range(seq_len):
            if j <= i:
                assert mask[i, j] == True, f"位置 ({i},{j}) 应为 True（可 attend）"
            else:
                assert mask[i, j] == False, f"位置 ({i},{j}) 应为 False（不可 attend）"
    
    print("  ✓ 掩码形状正确")
    print("  ✓ 下三角可见，上三角不可见")


def test_causal_mask_with_attention():
    """测试因果掩码在注意力中的应用"""
    print("\n测试因果掩码在注意力中的应用...")
    d_model = 64
    num_heads = 4
    seq_len = 6
    
    mha = MultiHeadAttention(d_model, num_heads)
    x = torch.randn(1, seq_len, d_model)
    
    # 创建因果掩码
    mask = CausalMask.create_causal_mask(seq_len)
    
    output, attn_weights = mha(x, x, x, mask=mask)
    
    # 检验：对角线以上的注意力权重应趋近于 0
    for head in range(num_heads):
        for i in range(seq_len):
            for j in range(i + 1, seq_len):
                assert attn_weights[0, head, i, j] < 0.01, \
                    f"Head {head}, 位置 ({i},{j}) 的注意力权重过大: {attn_weights[0, head, i, j]}"
    
    print("  ✓ 第 i 个位置对第 i+1 及之后位置的注意力趋近于 0")


def test_sinusoidal_encoding():
    """测试 Sinusoidal 位置编码"""
    print("\n测试 Sinusoidal 位置编码...")
    d_model = 512
    max_len = 100
    
    pe = SinusoidalPositionalEncoding(d_model, max_len)
    x = torch.randn(2, 20, d_model)
    
    output = pe(x)
    
    # 验证输出形状
    assert output.shape == (2, 20, d_model), f"输出形状错误: {output.shape}"
    
    # 验证位置编码被正确添加
    pos_encoding = pe.pe[:, :20, :]
    expected_output = x + pos_encoding
    assert torch.allclose(output, expected_output, atol=1e-6), "位置编码未正确添加"
    
    print("  ✓ 输出形状正确")
    print("  ✓ 位置编码正确添加")


def test_rope():
    """测试 RoPE"""
    print("\n测试 RoPE（旋转位置编码）...")
    d_model = 512
    num_heads = 8
    batch_size = 2
    seq_len = 10
    d_k = d_model // num_heads
    
    rope = RotaryPositionalEncoding(d_model)
    q = torch.randn(batch_size, num_heads, seq_len, d_k)
    k = torch.randn(batch_size, num_heads, seq_len, d_k)
    
    q_rot, k_rot = rope(q, k)
    
    # 验证形状不变
    assert q_rot.shape == q.shape, f"Q 旋转后形状错误: {q_rot.shape}"
    assert k_rot.shape == k.shape, f"K 旋转后形状错误: {k_rot.shape}"
    
    # 验证 RoPE 的性质：旋转矩阵是正交矩阵，不改变模长
    q_norm_original = torch.norm(q, dim=-1)
    q_norm_rotated = torch.norm(q_rot, dim=-1)
    assert torch.allclose(q_norm_original, q_norm_rotated, atol=1e-5), "RoPE 应保持 Q 的模长"
    
    print("  ✓ 旋转后形状不变")
    print("  ✓ 保持向量模长")


def test_position_comparison():
    """对比 Sinusoidal 和 RoPE"""
    print("\n对比 Sinusoidal 和 RoPE 的位置信息...")
    d_model = 64
    seq_len = 20
    
    # Sinusoidal：位置编码直接加到输入上
    sin_pe = SinusoidalPositionalEncoding(d_model, seq_len)
    sin_encoding = sin_pe.pe[0]  # (seq_len, d_model)
    
    # RoPE：计算旋转角度
    rope = RotaryPositionalEncoding(d_model)
    rope_cos = rope.cos_cache[:seq_len]  # (seq_len, d_model/2)
    
    # Sinusoidal 编码是绝对位置信息
    assert sin_encoding.shape == (seq_len, d_model)
    
    # RoPE 缓存也是绝对预计算，通过 position_ids 获取
    assert rope_cos.shape == (seq_len, d_model // 2)
    
    print("  ✓ Sinusoidal 编码形状:", sin_encoding.shape)
    print("  ✓ RoPE 缓存形状:", rope_cos.shape)


if __name__ == "__main__":
    print("=" * 50)
    print("Transformer 核心组件测试")
    print("=" * 50)
    
    test_multi_head_attention()
    test_causal_mask()
    test_causal_mask_with_attention()
    test_sinusoidal_encoding()
    test_rope()
    test_position_comparison()
    
    print("\n" + "=" * 50)
    print("✅ 所有测试通过！")
    print("=" * 50)