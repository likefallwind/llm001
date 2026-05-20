## 项目：构建 Transformer 编码器层

### 你将学到什么

- 理解残差连接如何解决深层网络的梯度消失问题
- 掌握 LayerNorm 的归一化机制及其与 BatchNorm 的核心区别
- 理解 FFN 层升维-非线性-降维的设计原理
- 将上述组件组合成可配置的 Transformer 编码器层

### 环境准备

**运行环境：**
- Python 3.8+
- PyTorch 2.0+

**安装依赖：**
```bash
pip install torch pytest
```

### 背景介绍

Transformer 架构是现代大语言模型的基础，而编码器层（Encoder Layer）是其核心单元。本项目将带领你从零实现一个完整的 Transformer 编码器层，掌握残差连接、LayerNorm 和 FFN 三大组件的原理与实现。这些组件的设计直接决定了模型能否有效训练——残差连接保证了梯度流动，LayerNorm 稳定了数值范围，FFN 提供了非线性表达能力。

### 任务分解

#### Task 1：实现残差连接（Residual Connection）

**目标：** 实现一个残差连接模块，理解跳跃连接在梯度流中的作用。

**提示：**
- 残差连接的核心公式：`output = x + sublayer(x)`
- 注意残差连接的维度匹配问题
- 参考 `src/residual.py` 中的框架代码

**对应文件：** `src/residual.py`

---

#### Task 2：实现 Layer Normalization

**目标：** 从零实现 LayerNorm，理解归一化维度选择与 ε 参数的作用。

**提示：**
- LayerNorm 对每个样本的最后一个维度进行归一化
- 需要学习可训练的 scale（γ）和 bias（β）参数
- ε（epsilon）参数防止除零，典型值为 1e-6

**对应文件：** `src/layernorm.py`

---

#### Task 3：实现前馈神经网络层（FFN）

**目标：** 实现 FFN 层，理解升维-非线性-降维的设计原理。

**提示：**
- FFN 通常包含两个线性变换：升维（d_model → d_ff）和降维（d_ff → d_model）
- 中间非线性激活函数可使用 ReLU 或 SwiGLU
- 可先实现标准 FFN，再尝试 SwiGLU 变体

**对应文件：** `src/ffn.py`

---

#### Task 4：组装完整的 Transformer 编码器层

**目标：** 将残差连接、LayerNorm、FFN 和注意力层组合成完整的编码器层。

**提示：**
- 标准布局：`input → LayerNorm → Attention → Residual → LayerNorm → FFN → Residual → output`
- 支持配置参数：d_model、num_heads、d_ff、dropout
- 确保各组件维度匹配

**对应文件：** `src/transformer_layer.py`

---

#### Task 5：验证与测试

**目标：** 编写测试用例验证各组件的正确性。

**提示：**
- 测试残差连接的维度保持
- 测试 LayerNorm 的均值和方差
- 测试 FFN 的输出维度
- 测试完整层的梯度流动

**对应文件：** `tests/test_components.py`

### 验收标准

- [ ] `ResidualConnection` 能正确处理维度匹配，`output.shape == input.shape`
- [ ] `LayerNorm` 归一化后均值接近 0，方差接近 1（忽略 ε 影响）
- [ ] `FFN` 输出维度与输入维度一致，升维因子可配置
- [ ] `TransformerEncoderLayer` 可正常前向传播，无维度错误
- [ ] 所有模块支持 GPU 迁移（如可用）

### 挑战任务（选做）

1. **实现 SwiGLU 激活函数变体**：SwiGLU = Swish(x) * Gate，其中 Gate 是一个独立的线性层产生的门控信号。查阅相关论文理解其相对于 ReLU 的优势，并实现 FFN-SwiGLU 版本。

2. **实现 Pre-Norm 与 Post-Norm 对比实验**：Transformer 中有两种残差布局——Pre-Norm（先 Norm 再子层）和 Post-Norm（先子层再 Norm）。实现两种布局，测量梯度范数，验证 Pre-Norm 在深层网络中的训练稳定性优势。