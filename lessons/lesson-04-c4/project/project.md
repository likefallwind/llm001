## 项目：Transformer 核心机制实现

### 你将学到什么

- 从零实现 Multi-Head Attention，掌握多头并行计算的原理
- 实现因果掩码（Causal Mask），防止信息泄露
- 实现 Sinusoidal 绝对位置编码和 RoPE 相对位置编码
- 理解不同位置编码的设计动机与适用场景

### 环境准备

**运行环境**
- Python 3.8+
- PyTorch 2.0+

**安装依赖**
```bash
pip install torch pytest
```

### 背景介绍

Transformer 之所以能成为大语言模型的基础架构，核心在于它解决了 RNN 的长距离依赖问题和并行计算问题。而 Transformer 的三大核心机制——多头注意力、因果掩码和位置编码——分别承担着不同的职责：多头注意力让模型能够并行关注不同子空间的特征；因果掩码确保语言模型只能看到前面的token；位置编码则为序列注入顺序信息。

### 任务分解

本项目将三大机制拆解为4个独立任务，你可以逐个击破。

---

#### Task 1：实现 Multi-Head Attention

**目标**：实现一个完整的多头注意力模块，支持并行计算多个注意力头，并能够对比单头和多头的表达能力差异。

**提示**：
- 使用 `torch.nn.Linear` 实现 Q/K/V 的线性变换
- 通过 `view` + `permute` 将张量分割为多个注意力头
- 缩放因子为 $\sqrt{d_k}$
- 参考 `transformer_components.py` 中的 `MultiHeadAttention` 类框架

**对应文件**：`src/transformer_components.py` 中的 `TODO Task 1` 部分

---

#### Task 2：实现因果掩码（Causal Mask）

**目标**：实现下三角因果掩码，确保序列中第 i 个位置只能看到第 0 到 i 个 token 的信息。

**提示**：
- 因果掩码是一个下三角矩阵，对角线以下为 0（可见），以上为 `-inf`（不可见）
- 使用 `torch.tril` 或 `torch.triu` 创建下三角矩阵
- 将掩码加到注意力分数上再进行 softmax

**对应文件**：`src/transformer_components.py` 中的 `TODO Task 2` 部分

---

#### Task 3：实现绝对位置编码（Sinusoidal）

**目标**：实现 Vaswani 等人提出的 Sinusoidal 位置编码，理解其数学直觉。

**提示**：
- 位置编码维度与模型维度 $d_{model}$ 相同
- 使用不同频率的正弦余弦函数：$PE_{pos,2i} = \sin(pos/10000^{2i/d})$，$PE_{pos,2i+1} = \cos(pos/10000^{2i/d})$
- 位置编码是固定值（不可学习），直接加到输入嵌入上

**对应文件**：`src/transformer_components.py` 中的 `TODO Task 3` 部分

---

#### Task 4：实现相对位置编码（RoPE）

**目标**：实现旋转位置编码 RoPE，理解其在长文本建模中的优势。

**提示**：
- RoPE 通过旋转矩阵对 Query 和 Key 进行编码
- 每相邻两个维度构成一个旋转子空间
- 旋转角度与相对位置成正比：$\theta_i = 10000^{-2i/d}$
- 旋转矩阵通过三角函数构造

**对应文件**：`src/transformer_components.py` 中的 `TODO Task 4` 部分

---

### 验收标准

完成项目后，你可以通过以下方式自行检验：

- [ ] `MultiHeadAttention` 能正确处理批量输入，输出维度与输入维度一致
- [ ] `create_causal_mask` 生成的掩码形状为 (seq_len, seq_len)，下三角部分全为 0
- [ ] 应用因果掩码后，第 i 个位置对第 i+1 及之后位置的注意力权重趋近于 0
- [ ] `SinusoidalPositionalEncoding` 输出形状为 (max_len, d_model)，频率递进正确
- [ ] `RoPE` 能正确旋转 Q/K，使得编码具有相对位置特性
- [ ] 运行测试脚本 `python src/test_components.py` 所有测试用例通过

### 挑战任务（选做）

1. **扩展多头表达力实验**：修改代码，对比不同头数（1, 4, 8）对模型表达能力的影响，统计注意力分布的熵值。

2. **长上下文优化**：实现 Flash Attention 的近似思想，在保持因果性的前提下减少显存占用。