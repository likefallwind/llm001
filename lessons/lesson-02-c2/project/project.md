# 项目：手写 Multi-Head Self-Attention

## 你将学到什么

1. **理解 QKV 的物理含义**：Query 是「我在找什么」，Key 是「我有什么特征」，Value 是「我包含什么信息」
2. **掌握 Scaled Dot-Product Attention 的数学原理**：为什么需要除以 √dk，如何避免梯度消失
3. **实现 Multi-Head Attention**：如何将注意力分头处理并拼接，增强模型的表达能力
4. **验证 attention 权重的可解释性**：通过可视化观察模型关注了哪些位置

## 环境准备

- Python 3.8+
- PyTorch 2.0+
- NumPy、Matplotlib（用于可视化）
- 无需 GPU，纯 CPU 即可运行

安装依赖：
```bash
pip install torch numpy matplotlib
```

## 背景介绍

在 Transformer 中，Self-Attention 是其核心组件。它允许序列中的每个位置都关注所有其他位置，并根据相关性加权聚合信息。GPT 等纯解码器模型完全基于 Self-Attention 构建，而机器翻译等编码器-解码器任务则使用注意力机制连接两端。理解 Self-Attention 的实现，是后续构建完整 Transformer 的基础。

## 任务分解

### Task 1：理解并实现 QKV 投影

**目标**：将输入序列通过三个独立的线性层，投影为 Query、Key、Value 三个矩阵，理解它们各自的语义角色。

**提示**：
- 你将编写 `create_qkv_projections(input_tensor, d_model, d_k)` 函数
- 三个投影矩阵 `W_q`、`W_k`、`W_v` 的形状均为 `(d_model, d_k)`
- 输入 `input_tensor` 形状为 `(batch_size, seq_len, d_model)`
- 输出 Q、K、V 的形状均为 `(batch_size, seq_len, d_k)`
- **你在本课学到的**：Q 是查询向量，代表当前位置「想要查找什么信息」；K 是键向量，代表每个位置的「特征标识」；V 是值向量，代表每个位置的「实际内容」

**对应文件**：`src/attention.py` 中的 `create_qkv_projections` 函数

---

### Task 2：实现 Scaled Dot-Product Attention

**目标**：实现经典的自注意力计算公式 `Attention(Q,K,V) = softmax(QK^T / √dk) V`，并理解缩放因子的作用。

**提示**：
- 你将编写 `scaled_dot_product_attention(Q, K, V, mask=None)` 函数
- 计算 `scores = Q @ K.transpose(-2, -1)`，形状 `(batch, seq_len, seq_len)`
- 缩放：`scores_scaled = scores / √dk`
- 如果传入 mask，需要在缩放后使用 `masked_fill` 将屏蔽位置设为 `-inf`
- 通过 `F.softmax` 得到注意力权重 `attention_weights`
- 最终输出 `attention_output = attention_weights @ V`，形状 `(batch, seq_len, d_k)`
- **你在本课学到的**：缩放因子 √dk 防止点积过大导致 softmax 梯度消失；mask 用于实现因果注意力（解码器）或忽略填充位置

**对应文件**：`src/attention.py` 中的 `scaled_dot_product_attention` 函数

---

### Task 3：实现 Multi-Head Attention

**目标**：将 d_model 维的输入分成多个头并行处理，最后拼接各头的输出，实现更丰富的注意力模式。

**提示**：
- 你将编写 `multi_head_attention(X, num_heads)` 函数
- 设置 `d_k = d_model // num_heads`（假设 d_model 可被 num_heads 整除）
- 首先调用 Task 1 的 QKV 投影
- 使用 `view` 将 Q、K、V 从 `(batch, seq_len, d_model)` 重塑为 `(batch, seq_len, num_heads, d_k)`，再转置为 `(batch, num_heads, seq_len, d_k)` 以便并行计算
- 调用 Task 2 的 Scaled Dot-Product Attention（输入形状需适配）
- 将输出从 `(batch, num_heads, seq_len, d_k)` 转置并重塑回 `(batch, seq_len, d_model)`
- 可选地添加线性投影 `W_o`
- **你在本课学到的**：多个头允许模型同时关注不同类型的相关性（如语法关系、语义关联）；拼接后的输出维度与输入相同，但表达能力更强

**对应文件**：`src/attention.py` 中的 `MultiHeadAttention` 类

---

### Task 4：可视化 attention 权重（选做）

**目标**：在简单序列上运行你的 Multi-Head Attention，打印并可视化注意力权重矩阵。

**提示**：
- 创建输入张量 `tokens = ["The", "cat", "sat", "on", "the", "mat"]`
- 运行 `multi_head_attention` 并提取 attention_weights
- 使用 `matplotlib` 热力图展示每个头的注意力分布
- **你在本课学到的**：不同头关注不同的模式，有些头可能捕捉「相邻词」关系，有些可能捕捉「主谓一致」等语法关系

**对应文件**：`src/visualize_attention.py`

---

### Task 5：验证梯度稳定性（选做挑战）

**目标**：对比有无缩放因子时，反向传播梯度的差异，验证 √dk 的实际效果。

**提示**：
- 定义相同的输入，分别计算有/无缩放的 attention 输出
- 对两个输出求梯度，观察梯度大小
- 使用 `torch.norm` 比较梯度范数
- **你在本课学到的**：当 dk 较大时，无缩放的注意力分数方差过大，导致 softmax 接近 one-hot，反向传播梯度几乎为零

**对应文件**：`src/test_gradient.py`

## 验收标准

- [ ] `create_qkv_projections` 输出的 Q、K、V 形状正确
- [ ] `scaled_dot_product_attention` 输出形状为 `(batch, seq_len, d_k)`
- [ ] Attention 权重经过 softmax，行和为 1
- [ ] `MultiHeadAttention` 输出形状与输入 `d_model` 相同
- [ ] 缩放因子正确使用 `√dk` 而非 `dk`
- [ ] Mask 机制正确将指定位置设为 `-inf`（不参与 softmax）
- [ ] 运行测试脚本无报错，attention 可视化输出热力图

## 挑战任务

1. **实现 causal mask**：修改 `scaled_dot_product_attention`，使解码器只能看到当前位置及之前的信息（用于 GPT 类模型的自回归生成）
2. **支持可学习的位置编码**：在 Multi-Head Attention 前添加可学习的位置嵌入，使模型能够区分序列中不同位置的token

## 项目目录结构

```
project/
├── project.md          # 本文件
├── src/
│   ├── attention.py    # 核心实现（需完成 TODO 部分）
│   ├── visualize_attention.py   # 可视化脚本
│   └── test_gradient.py         # 梯度测试脚本
└── answer/
    └── attention.py    # 参考实现（完整可运行）
```

运行方式：
```bash
# 测试核心功能
python -m pytest src/test_*.py -v

# 可视化注意力
python src/visualize_attention.py

# 测试梯度稳定性
python src/test_gradient.py
```