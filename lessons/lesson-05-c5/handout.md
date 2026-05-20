# 第 5 课 · Transformer 核心组件：残差、Norm 与 FFN

<think>用户需要我撰写一个关于 Transformer 核心组件的详细讲义 handout.md。让我仔细分析需求：

1. 课程是《从零到一构建大语言模型：代码驱动的LLM实战课》
2. 目标受众：有一定基础的入门开发者
3. 课标题：第 5 课 · Transformer 核心组件：残差、Norm 与 FFN
4. 需要 1500-2500 字
5. 包含 4 个小节：残差连接、LayerNorm、FFN、完整 Block 组装
6. 每个概念需要：概念解释 + 示例（必要时含代码）+ 易错点
7. 讲义服务于项目，需要点明"你马上会在本课项目里用到它"
8. 底层原理与进阶内容只给路标
9. 不要一级标题，用 ## 分节
10. 全部使用中文，代码注释也用中文
11. 不要包含"项目""实战"等字眼
12. 输出纯 Markdown 字符串

让我规划讲义结构：

## 5.1 残差连接与跳跃连接
- 概念解释：什么是残差连接，为什么有效
- 梯度流分析
- Transformer 中的残差布局设计
- 代码示例
- 易错点

## 5.2 Layer Normalization


- 归一化的必要性
- 维度选择（与 BatchNorm 对比）
- ε 参数的作用
- PyTorch 实现
- 易错点

## 5.3 前馈神经网络（FFN）
- 升维-非线性-降维的设计
- SwiGLU 等激活函数变体
- 代码实现
- 易错点

## 5.4 完整 Encoder/Decoder Block 组装
- 组合前面的组件
- 配置参数
- 实际应用示例

关键是要确保内容既覆盖理论原理，又包含可运行的代码片段，让读者能够真正理解并应用这些概念。
</think>



## 5.1 残差连接与跳跃连接

### 核心概念：何为残差

残差连接（Residual Connection）又称跳跃连接（Skip Connection），其数学形式极为简洁：对于一个子层的输入 $x$，输出不是传统的 $f(x)$，而是 $x + f(x)$，其中 $f(x)$ 是该子层学到的"残差"或"增量"。这个加法操作看似无关紧要，却是现代深度学习最重要的设计之一。

理解残差连接的关键在于**梯度流**。在反向传播中，损失对输入的梯度可以分解为：

$$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial \text{output}} \cdot \frac{\partial \text{output}}{\partial x}$$

由于 $\text{output} = x + f(x)$，对 $x$ 求导得到：

$$\frac{\partial \text{output}}{\partial x} = 1 + \frac{\partial f(x)}{\partial x}$$

这个恒为 1 的项——**直通路径（shortcut path）**——确保了梯度能够毫无衰减地流向网络浅层。这意味着即使子层 $f(x)$ 的梯度趋于零（梯度消失），整个网络仍能有效学习。ResNet 的作者正是凭借这一洞察，在 ImageNet 上将网络深度从 20 层推进到 1101 层。

### Transformer 中的残差布局

在 Transformer 架构中，残差连接应用于两个位置：**多头自注意力（Multi-Head Attention）子层**和**前馈神经网络（FFN）子层**。具体而言：

- **注意力子层残差**：输入首先进入注意力机制，产生输出后与原始输入相加，再送入 LayerNorm
- **FFN 子层残差**：同样模式，输入 → FFN → 残差相加 → LayerNorm

```python
class TransformerLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x, mask=None):
        # 残差连接模式：输入先送入子层，结果与输入相加
        # 1. 注意力子层 + 残差
        attn_output = self.attention(x, x, x, mask)
        x = x + attn_output
        x = self.norm1(x)  # 残差后紧跟 LayerNorm
        
        # 2. FFN 子层 + 残差
        ffn_output = self.ffn(x)
        x = x + ffn_output
        x = self.norm2(x)
        
        return x
```

**你马上会在本课项目里用到它**：上述 `TransformerLayer` 类就是我们后续堆叠完整 Encoder 和 Decoder 的基础单元，残差连接确保了深层网络的可训练性。

### 易错点：残差连接的位置与顺序

许多初学者会混淆 LayerNorm 与残差连接的相对顺序。Transformer 原论文采用 **Post-LN**（先残差后归一化）：`x = x + Sublayer(x); x = LayerNorm(x)`。但研究表明 **Pre-LN**（先归一化后残差）在实践中更稳定：

```python
# Pre-LN 方式（现代主流）
def forward_pre_ln(self, x, mask=None):
    x_norm = self.norm1(x)
    attn_output = self.attention(x_norm, x_norm, x_norm, mask)
    x = x + attn_output
    
    x_norm = self.norm2(x)
    ffn_output = self.ffn(x_norm)
    x = x + ffn_output
    return x
```

选择哪种方式取决于具体任务，两者都能工作，但 Pre-LN 对学习率调整更友好。

---

## 5.2 Layer Normalization

### 核心概念：归一化维度

Layer Normalization（层归一化）与 Batch Normalization（批归一化）都是将数值约束在稳定范围的技巧，但它们**沿着不同的维度计算均值和方差**。

| 归一化方法 | 计算均值的维度 | 适用场景 |
|-----------|---------------|---------|
| BatchNorm | batch × height × width（跨样本） | batch 较大时；CNN 常用 |
| LayerNorm | height × width × features（单样本内） | batch 可能为 1；RNN/Transformer 常用 |

对于 Transformer 的输入 `[batch_size, seq_len, d_model]`，LayerNorm 对每个 token 的所有特征维度（最后一维）计算统计量：

```python
def layer_norm(x, eps=1e-6):
    """
    输入 x 形状: [batch, seq_len, d_model]
    对最后一维（d_model）归一化
    """
    mean = x.mean(dim=-1, keepdim=True)   # [batch, seq_len, 1]
    std = x.std(dim=-1, keepdim=True)      # [batch, seq_len, 1]
    return (x - mean) / (std + eps)
```

### ε 参数的作用

代码中的 `eps`（通常取 `1e-6`）是防止除零的平滑项。归一化后，LayerNorm 还会引入可学习的仿射变换：

$$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

其中 $\gamma$（scale）和 $\beta$（bias）是可学习参数，$\epsilon$ 确保分母永远不为零。在数值稳定性敏感的混合精度训练中，`eps` 可能需要适当调大。

### PyTorch 原生实现对比

PyTorch 提供了内置的 `nn.LayerNorm`，其用法简洁明了：

```python
layer_norm = nn.LayerNorm(
    normalized_shape=d_model,  # 归一化的维度大小
    eps=1e-6,                   # 数值稳定性参数
    elementwise_affine=True     # 是否使用可学习 scale/bias
)

# 前向传播
output = layer_norm(x)  # 输入 [batch, seq_len, d_model]
```

**你马上会在本课项目里用到它**：在组装完整 Transformer Block 时，你会看到 LayerNorm 出现在每个子层之后（Post-LN）或子层之前（Pre-LN），它稳定了激活值分布，使模型对学习率不那么敏感。

### 易错点：归一化维度不匹配

最常见的错误是混淆了 LayerNorm 和 BatchNorm 的适用维度。如果在 Transformer 中误用了 BatchNorm，`batch_size=1` 时会导致归一化统计量失效（方差为 0）。另一个易错点是 `normalized_shape` 参数——它必须精确匹配你想要归一化的维度大小。

> **进阶路标**：RMSNorm 是一种简化变体，只计算均方根而省略均值，实验表明能取得与 LayerNorm 相近的效果且计算更高效。详见《Root Mean Square Layer Normalization》论文。

---

## 5.3 前馈神经网络（FFN）

### 核心概念：升维-非线性-降维

FFN（全连接前馈网络）是 Transformer 中除了注意力机制之外的另一主要组件。它由两层线性变换夹着一个非线性激活函数组成，典型的隐藏维度是输入维度的 4 倍：

$$\text{FFN}(x) = \sigma(x W_1 + b_1) W_2 + b_2$$

其中 $W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$，$W_2 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$，通常 $d_{\text{ff}} = 4 \times d_{\text{model}}$。

**为什么要升维？** 低维空间表达能力有限，将特征映射到更高维空间后，激活函数能在更丰富的非线性区域工作，从而增加模型的表达能力。类似"先拉伸再弯曲"的直觉。降维回原始维度则保持与其他组件的接口一致性。

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        # 线性层 1：升维
        self.linear1 = nn.Linear(d_model, d_ff)
        # 非线性激活
        self.activation = nn.GELU()
        # 线性层 2：降维
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x
```

### 激活函数的选择

原版 Transformer 使用 ReLU，但现代模型普遍采用 **GELU（Gaussian Error Linear Unit）**：

$$\text{GELU}(x) = x \cdot \Phi(x)$$

其中 $\Phi$ 是标准正态分布的 CDF。GELU 可以看作是一种平滑的、概率加权的 ReLU，在 BERT、GPT 等主流模型中被广泛采用。

### SwiGLU 变体

**SwiGLU**（Swish-Gated Linear Unit）是 LLaMA 等模型采用的高效变体，结合了门控机制：

```python
class SwiGLUFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        # 三个线性投影，而非传统的两个
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_model, d_ff)  # 门控投影
        self.w3 = nn.Linear(d_ff, d_model)  # 输出投影
        
        self.act = nn.SiLU()  # Swish = x * sigmoid(x)
    
    def forward(self, x):
        # SwiGLU: gate(x) * activation(x)
        return self.w3(self.act(self.w1(x)) * self.w2(x))
```

门控机制让模型能够选择性地信息流过，类似于 LSTM 的门控思想。SwiGLU 在大规模语言模型中表现出色，成为新的事实标准。

**你马上会在本课项目里用到它**：在组装 `TransformerLayer` 时，你可以在 `FeedForward` 类的位置选择使用标准 FFN 或 SwiGLU 版本，配置化设计让切换变体变得简单。

### 易错点：FFN 与注意力机制的并行性

FFN 在每个 token 位置独立操作（position-wise），这与注意力的全局交互形成互补。常见的误解是认为 FFN 可以被注意力替代——实际上两者各司其职：注意力聚合信息流，FFN 变换单个 token 的表示。设计时不应省略 FFN。

> **进阶路标**：FFN 占据了 Transformer 参数量的约 2/3（因为 $W_1$ 和 $W_2$ 维度较大）。MoE（Mixture of Experts）架构通过将 FFN 拆分为多个专家网络并动态路由，在保持推理成本可控的同时大幅增加模型容量。详见 Switch Transformer 论文。

---

## 5.4 完整 Transformer Block 组装

### 从模块到 Block

将前述三个组件组合起来，我们得到一个完整的 Transformer 层：

```python
class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # 核心组件
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Pre-LN 配置（更稳定）
        x_norm = self.norm1(x)
        attn_out = self.self_attention(x_norm, x_norm, x_norm, mask)
        x = x + self.dropout(attn_out)  # 残差连接
        
        x_norm = self.norm2(x)
        ffn_out = self.ffn(x_norm)
        x = x + self.dropout(ffn_out)   # 残差连接
        
        return x
```

Decoder 层在此基础上增加一个**cross-attention（交叉注意力）**子层，用于关注 Encoder 的输出。

### 可配置的 Block 设计

为了让架构更灵活，我们将关键超参数暴露为可配置项：

```python
def build_transformer_layer(
    d_model=512,
    num_heads=8,
    d_ff=2048,
    dropout=0.1,
    use_swiglu=False,
    use_pre_ln=True
):
    """构建一个可配置的 Transformer 层"""
    ffn = SwiGLUFeedForward(d_model, d_ff) if use_swiglu else FeedForward(d_model, d_ff)
    
    layer = TransformerEncoderLayer(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff if not use_swiglu else d_ff * 2,  # SwiGLU 需要更大隐藏维度
        dropout=dropout
    )
    # 如需切换 Pre-LN/Post-LN，可在此扩展
    return layer
```

**你马上会在本课项目里用到它**：后续堆叠 $N$ 个这样的层，就构成了完整的 Encoder 或 Decoder。模型容量（depth）由层数决定，宽度由 `d_model` 决定，这些都将在项目中通过配置文件统一管理。

### 组装多个 Block

```python
class TransformerEncoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
    
    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.final_norm(x)
```

注意最后一层之后通常还有一个 LayerNorm，这是原始 Transformer 论文的惯例，确保输出分布稳定。

### 易错点：层数与参数量的关系

堆叠更多层能增加模型容量，但也会带来训练难度——需要更小的学习率或更多的 warm-up 步骤。另外，每增加一层，推理延迟线性增长，实际部署时需在性能和效果间权衡。初学者常误以为"层数越多越好"，实际上存在显著的边际效益递减。

> **进阶路标**：如果你对 Transformer 架构的演进感兴趣，可以进一步了解 LayerScale（残差后乘以小常数）、DeepNorm（一种归一化技巧）等稳定深层 Transformer 训练的技术。