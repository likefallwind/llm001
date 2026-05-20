"""
测试缩放因子对梯度稳定性的影响

目标：对比有无缩放因子时，反向传播梯度的差异，
验证 √dk 的实际效果。dk 较大时，无缩放的注意力分数方差过大，
导致 softmax 接近 one-hot，反向传播梯度几乎为零。

运行方式: python src/test_gradient.py
"""

import torch
import torch.nn.functional as F
import math


def scaled_dot_product_attention(Q, K, V):
    """
    带缩放的注意力
    """
    d_k = Q.shape[-1]
    scores = torch.matmul(Q, K.transpose(-2, -1))
    scores_scaled = scores / math.sqrt(d_k)  # 缩放
    attention_weights = F.softmax(scores_scaled, dim=-1)
    output = torch.matmul(attention_weights, V)
    return output


def unscaled_dot_product_attention(Q, K, V):
    """
    不带缩放的注意力（对比实验）
    """
    scores = torch.matmul(Q, K.transpose(-2, -1))
    # 注意：这里不使用缩放
    attention_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, V)
    return output


def test_gradient_stability():
    """测试不同 dk 下缩放因子对梯度的影响"""
    print("="*60)
    print("测试: 缩放因子对梯度稳定性的影响")
    print("="*60)

    batch_size, seq_len = 4, 20

    # 测试不同的 dk 值
    dk_values = [64, 256, 512, 1024]

    results = []

    for d_k in dk_values:
        print(f"\nd_k = {d_k}:")

        # 创建随机输入
        Q = torch.randn(batch_size, seq_len, d_k, requires_grad=True)
        K = torch.randn(batch_size, seq_len, d_k, requires_grad=True)
        V = torch.randn(batch_size, seq_len, d_k, requires_grad=True)

        # 目标输出（用于计算损失）
        target = torch.randn(batch_size, seq_len, d_k)

        # ===== 带缩放的注意力 =====
        Q_scaled = Q.clone().detach().requires_grad_(True)
        K_scaled = K.clone().detach().requires_grad_(True)
        V_scaled = V.clone().detach().requires_grad_(True)

        output_scaled = scaled_dot_product_attention(Q_scaled, K_scaled, V_scaled)
        loss_scaled = F.mse_loss(output_scaled, target)
        loss_scaled.backward()

        # 计算梯度范数
        grad_Q_scaled_norm = Q_scaled.grad.norm().item()
        grad_K_scaled_norm = K_scaled.grad.norm().item()

        # ===== 不带缩放的注意力 =====
        Q_unscaled = Q.clone().detach().requires_grad_(True)
        K_unscaled = K.clone().detach().requires_grad_(True)
        V_unscaled = V.clone().detach().requires_grad_(True)

        output_unscaled = unscaled_dot_product_attention(Q_unscaled, K_unscaled, V_unscaled)
        loss_unscaled = F.mse_loss(output_unscaled, target)
        loss_unscaled.backward()

        grad_Q_unscaled_norm = Q_unscaled.grad.norm().item()
        grad_K_unscaled_norm = K_unscaled.grad.norm().item()

        # 打印结果
        print(f"  带缩放    - 梯度范数 Q: {grad_Q_scaled_norm:.6f}, K: {grad_K_scaled_norm:.6f}")
        print(f"  不带缩放  - 梯度范数 Q: {grad_Q_unscaled_norm:.6f}, K: {grad_K_unscaled_norm:.6f}")

        ratio = grad_Q_scaled_norm / (grad_Q_unscaled_norm + 1e-8)
        print(f"  缩放/不缩放比例: {ratio:.4f}")

        results.append({
            'd_k': d_k,
            'scaled_Q_norm': grad_Q_scaled_norm,
            'unscaled_Q_norm': grad_Q_unscaled_norm,
            'ratio': ratio
        })

    # 汇总分析
    print("\n" + "="*60)
    print("分析总结")
    print("="*60)
    print("\n| d_k  | 带缩放梯度范数 | 不带缩放梯度范数 | 比例 |")
    print("|------|---------------|-----------------|------|")
    for r in results:
        print(f"| {r['d_k']:4d} | {r['scaled_Q_norm']:13.6f} | {r['unscaled_Q_norm']:15.6f} | {r['ratio']:.4f} |")

    print("\n💡 结论：当 dk 较大时，不带缩放的梯度更小，这是因为")
    print("   点积的方差与 dk 成正比，dk 越大，softmax 的梯度越小")
    print("   缩放因子 √dk 使点积的方差归一化，从而稳定梯度")


def test_softmax_gradient():
    """测试 softmax 在不同输入尺度下的梯度"""
    print("\n" + "="*60)
    print("测试: softmax 在不同输入尺度下的行为")
    print("="*60)

    seq_len = 10
    input_scale = [1.0, 5.0, 10.0, 20.0]

    for scale in input_scale:
        # 创建输入（只有一个位置值较大）
        x = torch.zeros(1, seq_len)
        x[0, 0] = scale  # 一个明显的峰值

        probs = F.softmax(x, dim=-1)
        grad = torch.autograd.grad(
            outputs=probs,
            inputs=x,
            grad_outputs=torch.ones_like(probs)
        )[0]

        print(f"\n输入峰值 = {scale}:")
        print(f"  softmax 输出: {probs[0].detach().numpy().round(3)}")
        print(f"  梯度范数: {grad.norm().item():.6f}")
        print(f"  最大梯度位置: {grad.argmax().item()}")

        # 峰值越大，分布越 sharp，梯度越小
        if probs[0, 0] > 0.99:
            print(f"  ⚠️  softmax 接近 one-hot，梯度接近零")


if __name__ == "__main__":
    test_gradient_stability()
    test_softmax_gradient()

    print("\n" + "="*60)
    print("✅ 梯度稳定性测试完成！")
    print("="*60)