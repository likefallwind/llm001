"""
可视化 Multi-Head Attention 的注意力权重
使用热力图展示模型在简单句子上关注了哪些位置

运行方式: python src/visualize_attention.py
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

from attention import MultiHeadAttention


def visualize_attention(tokens, attention_weights, num_heads_to_show=4):
    """
    可视化注意力权重

    参数：
        tokens: token 列表
        attention_weights: 形状 (num_heads, seq_len, seq_len) 的注意力权重
        num_heads_to_show: 要显示的头数
    """
    num_heads = attention_weights.shape[0]
    seq_len = len(tokens)

    # 创建子图
    fig, axes = plt.subplots(2, num_heads_to_show // 2, figsize=(14, 6))
    axes = axes.flatten()

    for i in range(min(num_heads_to_show, num_heads)):
        ax = axes[i]
        weights = attention_weights[i].detach().numpy()

        # 绘制热力图
        im = ax.imshow(weights, cmap='Blues', aspect='auto')

        # 设置标签
        ax.set_xticks(range(seq_len))
        ax.set_yticks(range(seq_len))
        ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(tokens, fontsize=8)
        ax.set_title(f'Head {i+1}', fontsize=10)

        # 添加颜色条
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle('Multi-Head Attention 可视化', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('attention_heatmap.png', dpi=150, bbox_inches='tight')
    print("✅ 注意力热力图已保存至 attention_heatmap.png")
    plt.show()


def demo_with_sentence():
    """使用简单句子演示注意力模式"""
    print("="*50)
    print("演示: 分析句子 'The cat sat on the mat' 的注意力模式")
    print("="*50)

    # 定义句子和参数
    tokens = ["The", "cat", "sat", "on", "the", "mat"]
    d_model = 64
    num_heads = 8

    # 创建模型
    mha = MultiHeadAttention(d_model, num_heads)

    # 创建输入张量（随机初始化，实际应用中会通过嵌入层）
    batch_size = 1
    seq_len = len(tokens)
    x = torch.randn(batch_size, seq_len, d_model)

    # 前向传播
    output, attention_weights = mha(x, x, x)

    # attention_weights 形状: (batch, num_heads, seq_len, seq_len)
    print(f"输入: {tokens}")
    print(f"注意力权重形状: {attention_weights.shape}")

    # 打印每个头对第一个位置（"The"）的注意力
    print("\n各头对 'The' 位置的注意力分布:")
    for h in range(num_heads):
        attn_to_the = attention_weights[0, h, 0].detach().numpy()
        max_idx = np.argmax(attn_to_the)
        print(f"  头 {h}: {attn_to_the.round(3)} -> 最高关注: '{tokens[max_idx]}'")

    # 可视化
    visualize_attention(tokens, attention_weights[0], num_heads_to_show=min(4, num_heads))


def demo_self_vs_cross_attention():
    """演示自注意力与交叉注意力的区别"""
    print("\n" + "="*50)
    print("演示: 自注意力 vs 交叉注意力")
    print("="*50)

    d_model = 64
    num_heads = 4
    mha = MultiHeadAttention(d_model, num_heads)

    # 自注意力：Q、K、V 都来自同一个序列
    source = torch.randn(1, 5, d_model)
    output_self, _ = mha(source, source, source)
    print(f"自注意力输入形状: {source.shape}")
    print(f"自注意力输出形状: {output_self.shape}")

    # 交叉注意力：Q 来自目标序列，K、V 来自源序列
    target = torch.randn(1, 3, d_model)
    output_cross, _ = mha(target, source, source)
    print(f"\n交叉注意力 - Query 输入形状: {target.shape}")
    print(f"交叉注意力 - Key/Value 输入形状: {source.shape}")
    print(f"交叉注意力输出形状: {output_cross.shape}")
    print("\n💡 这就是机器翻译中编码器-解码器使用的注意力模式")


if __name__ == "__main__":
    demo_with_sentence()
    demo_self_vs_cross_attention()