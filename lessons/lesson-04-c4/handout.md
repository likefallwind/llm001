# 第 4 课 · 多头注意力、因果掩码与位置编码实现

## 4.1 多头注意力：并行计算与表达能力提升

### 概念解释

在上一课中，我们了解了自注意力机制的基本原理：每个 Token 通过 Query、Key、Value 三个向量，计算与其他所有 Token 的相关性分数，然后聚合信息。但仔细思考会发现一个问题——**单一的注意力头只能捕捉一种类型的相关性**。

举例来说，在句子"The cat sat on the mat"中，一个注意力头可能关注"cat"和"sat"之间的主谓关系，另一个注意力头可能关注"on"和"mat"之间的介词-宾语关系。如果只有一个注意力头，我们就只能用同一个权重矩阵去捕捉所有这些不同的语义关系。

**多头注意力（Multi-Head Attention）** 的核心思想很简单：**将 Query、Key、Value 分别投影到多个低维子空间，在每个子空间独立计算注意力，然后将结果拼接起来**。这样每个头可以专注于学习不同类型的依赖关系。

数学上，假设我们有 $h$ 个注意力头，隐藏维度为 $d_{model}$，则每个头的维度为 $d_k = d_v = d_{model} / h$。计算过程为：

```
MultiHead(Q, K, V) = Concat(head_1, head_2, ..., head_h) · W_O
where head_i = Attention(Q · W_Q^i, K · W_K^i, V · W_V^i)
```

### 代码实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    """
    多头自注意力机制实现
    
    参数:
        d_model: 模型隐藏层维度
        num_heads: 注意力头数量
    """
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度
        
        # 线性投影层：d_model -> d_model（所有头共享）
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def split_heads(self, x, batch_size):
        """
        将隐藏维度分割成多个头
        输入形状: (batch_size, seq_len, d_model)
        输出形状: (batch_size, num_heads, seq_len, d_k)
        """
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        return x.permute(0, 2, 1, 3)  # 调整维度顺序
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # 1. 线性投影
        Q = self.W_q(query)  # (batch, seq_len, d_model)
        K = self.W_k(key)
        V = self.W_v(value)
        
        # 2. 分割成多个头
        Q = self.split_heads(Q, batch_size)  # (batch, heads, seq_len, d_k)
        K = self.split_heads(K, batch_size)
        V = self.split_heads(V, batch_size)
        
        # 3. 缩放点积注意力
        # K 转置: (batch, heads, d_k, seq_len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # 4. 应用掩码（因果掩码或填充掩码）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # 5. Softmax 获取注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        
        # 6. 加权求和
        attention_output = torch.matmul(attention_weights, V)  # (batch, heads, seq_len, d_k)
        
        # 7. 合并多头: (batch, heads, seq_len, d_k) -> (batch, seq_len, d_model)
        attention_output = attention_output.permute(0, 2, 1, 3).contiguous()
        attention_output = attention_output.view(batch_size, -1, self.d_model)
        
        # 8. 最终线性投影
        output = self.W_o(attention_output)
        
        return output, attention_weights
```

### 多头 vs 单头的表达能力对比

```python
# 对比实验：观察不同头数对模型表征的影响
def compare_attention_patterns():
    """
    演示多头注意力如何捕获不同类型的关系
    """
    d_model = 64
    num_heads = 8
    seq_len = 10
    batch_size = 1
    
    # 创建示例输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 单头注意力
    single_head = MultiHeadAttention(d_model, num_heads=1)
    # 多头注意力
    multi_head = MultiHeadAttention(d_model, num_heads=num_heads)
    
    _, single_attn = single_head(x, x, x)
    _, multi_attn = multi_head(x, x, x)
    
    print(f"单头注意力权重形状: {single_attn.shape}")  # (1, 1, 10, 10)
    print(f"多头注意力权重形状: {multi_attn.shape}")   # (1, 8, 10, 10)
    
    # 多头注意力的优势：
    # 1. 每个头可以学习不同的注意力模式
    # 2. 计算并行度高，不增加参数量（相比单头扩维）
    # 3. 稳定的梯度流动
```

### 易错点

**陷阱一：头数设置不当导致信息丢失。** 如果 `d_model` 不能被 `num_heads` 整除，会抛出异常。更重要的是，如果 `d_k` 设置过小（如 `d_k = 1`），每个头的表达能力会严重不足，模型难以学习有意义的注意力模式。

**陷阱二：混淆多头与多层。** 多头是在同一层并行计算多个注意力，而多Encoder/Decoder层是堆叠多个注意力层。两者可以叠加使用——实际应用中，我们通常既有多个头，也有多个层。

**陷阱三：忘记残差连接。** 在实际 Transformer 架构中，多头注意力的输出通常会经过残差连接（Add）和层归一化（Norm）。如果忘记这一点，梯度流动会受影响，训练会变得困难。

---

## 4.2 因果掩码：防止信息泄漏的下三角设计

### 概念解释

在训练自回归语言模型时，我们需要预测下一个 Token。假设我们要预测句子"The cat sat on the mat"的第 5 个 Token "on"，理论上模型只能看到前 4 个 Token（"The cat sat"），而不能偷看第 5 个及之后的 Token。

**因果掩码（Causal Mask）** 确保了这种"未来信息不可见"的约束。它的核心是一个下三角矩阵：

```
位置:     0    1    2    3    4    5
Token:   The  cat  sat  on   the  mat
位置 0:   1    0    0    0    0    0    ← 预测第0个词，只能看到自己
位置 1:   1    1    0    0    0    0    ← 预测第1个词，看到位置0和1
位置 2:   1    1    1    0    0    0    ← 预测第2个词，看到位置0、1、2
位置 3:   1    1    1    1    0    0    ← 预测第3个词，看到位置0、1、2、3
...
```

在代码中，我们用 `1` 表示"可以attend to"，`0` 或 `-inf` 表示"不能attend"。

### 代码实现

```python
def create_causal_mask(seq_len, device='cpu'):
    """
    创建因果掩码（上三角为负无穷，下三角为1）
    
    返回形状: (seq_len, seq_len)
    """
    # 创建一个上三角矩阵，对角线以上为1（要掩码的位置）
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
    
    # 将要掩码的位置设为负无穷
    mask = mask.masked_fill(mask == 1, float('-inf'))
    
    return mask

def create_causal_mask_optimized(seq_len, device='cpu'):
    """
    更高效的因果掩码创建方式（无需生成完整矩阵）
    适用于超长序列
    """
    # 创建一个下三角矩阵（不含对角线）
    # 位置 (i, j) 如果 j <= i 则为0（可见），否则为-inf（不可见）
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
    return mask

class CausalSelfAttention(nn.Module):
    """
    带因果掩码的自注意力层（Decoder 中使用）
    """
    def __init__(self, d_model, num_heads, max_seq_len=512):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.max_seq_len = max_seq_len
        
        # 预计算并缓存因果掩码（避免每次前向传播都重新计算）
        self.register_buffer(
            'causal_mask', 
            create_causal_mask(max_seq_len)
        )
    
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # 创建因果掩码（动态长度）
        if seq_len <= self.max_seq_len:
            # 使用预计算的掩码
            causal_mask = self.causal_mask[:seq_len, :seq_len]
        else:
            # 序列超过预计算长度，重新生成
            causal_mask = create_causal_mask(seq_len, x.device)
        
        # 添加批次维度并广播
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)
        
        output, attn_weights = self.attn(x, x, x, mask=causal_mask)
        return output, attn_weights
```

### 动态序列长度的掩码处理

```python
def dynamic_mask_example():
    """
    演示如何处理不同长度的序列
    """
    # 批次中的序列长度可能不同
    batch_seq_lens = [12, 8, 15]  # 三个样本的序列长度
    
    for seq_len in batch_seq_lens:
        mask = create_causal_mask(seq_len)
        print(f"序列长度 {seq_len}:")
        print(mask[:5, :5])  # 只打印前5x5部分
        print()
```

### 易错点

**陷阱一：因果掩码与填充掩码混淆。** 因果掩码（`causal_mask`）防止看到未来 Token，而填充掩码（`padding_mask`）用于忽略输入中的 padding 位置。两者需要分别计算，然后合并使用。常见做法是 `final_mask = causal_mask & padding_mask`。

**陷阱二：在 Encoder 中错误使用因果掩码。** Encoder 的自注意力应该看到完整的输入序列，不需要因果掩码。因果掩码只用于 Decoder 或语言模型的训练阶段。

**陷阱三：推理时忽略掩码的正确索引。** 在自回归生成时，我们需要逐步生成 Token。每次生成新 Token 时，要确保之前的因果掩码仍然有效。如果使用 KV Cache（键值缓存），掩码的处理会略有不同，需要特别小心。

---

## 4.3 绝对位置编码：Sinusoidal 编码的数学直觉

### 概念解释

自注意力机制本身是**位置无关**的——它将输入序列视为一个集合，无论 Token 出现在哪个位置，计算方式都完全相同。但语言是高度依赖顺序的，"狗咬人"和"人咬狗"的含义完全不同。

**绝对位置编码（Absolute Position Encoding）** 通过向输入嵌入添加位置信息来解决这个问题。Transformer 原论文使用了正弦/余弦位置编码：

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

**为什么选择正弦和余弦函数？**

1. **周期性与不同频率**：不同的维度 $i$ 对应不同的频率（由 $10000^{2i/d}$ 控制）。低维度 $i$ 对应高频变化，高维度 $i$ 对应低频（甚至全局）变化。

2. **任意位置的外推**：正余弦函数的周期性使得我们可以计算任意位置的位置编码，不受训练时最大长度的限制。

3. **相对位置的线性关系**：
   $$\sin(A - B) = \sin A \cos B - \cos A \sin B$$
   这意味着 $PE_{pos}$ 和 $PE_{pos+k}$ 之间存在可以通过线性变换转换的关系，模型更容易学习相对位置信息。

### 代码实现

```python
class SinusoidalPositionEncoding(nn.Module):
    """
    正弦/余弦位置编码
    
    特点：
    - 每个位置都有一个唯一的位置向量
    - 不同维度使用不同频率的正弦/余弦函数
    - 可以处理任意长度的序列（数学上）
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        # 创建位置编码矩阵
        # 形状: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        
        # 位置索引: (max_len, 1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 计算除数项: 10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * 
            (-math.log(10000.0) / d_model)
        )
        
        # 偶数维度使用 sin，奇数维度使用 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 注册为 buffer（不作为模型参数，但会随模型保存/加载）
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        x: (batch_size, seq_len, d_model)
        返回: 添加了位置编码的嵌入
        """
        seq_len = x.size(1)
        # 添加位置编码：直接相加
        return x + self.pe[:seq_len, :]
```

### 可学习的绝对位置编码

```python
class LearnedPositionEncoding(nn.Module):
    """
    可学习的位置编码（BERT 等模型使用）
    
    与 Sinusoidal 的区别：
    - 位置编码作为可学习的参数
    - 理论上有更强的表达能力
    - 但缺乏外推能力
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.position_embeddings = nn.Embedding(max_len, d_model)
        
        # 初始化位置编码
        nn.init.trunc_normal_(self.position_embeddings.weight, std=0.02)
    
    def forward(self, x):
        """
        x: (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.size(0), x.size(1), x.size(2)
        
        # 创建位置索引 [0, 1, 2, ..., seq_len-1]
        position_ids = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        
        # 获取位置嵌入并相加
        position_embeddings = self.position_embeddings(position_ids)
        return x + position_embeddings
```

### 易错点

**陷阱一：位置编码维度与模型维度不匹配。** 确保 `SinusoidalPositionEncoding` 的 `d_model` 与输入嵌入维度完全一致，否则相加操作会失败。

**陷阱二：忘记将位置编码注册为 buffer。** 如果不使用 `register_buffer`，位置编码不会随模型移动到正确的设备（如 GPU），导致运行时错误。

**陷阱三：可学习位置编码的外推问题。** 如果训练时最大序列长度为 512，使用可学习位置编码时，无法处理超过 512 长度的序列（索引超出范围）。而 Sinusoidal 编码理论上可以处理任意长度。

---

## 4.4 相对位置编码：RoPE 旋转编码的优雅设计

### 概念解释

绝对位置编码有一个明显的局限性：**它编码的是"Token 在序列中的绝对位置"，而不是"Token 之间的距离"**。然而，在许多语言任务中，Token 之间的相对距离往往比绝对位置更重要。例如，在"The very very very big dog"中，三个"very"与"big"的关系是等价的——它们都是"big"的修饰语，距离分别是 3、2、1。

**相对位置编码（Relative Position Encoding）** 直接建模 Token 之间的相对距离。**RoPE（Rotary Position Embedding，旋转位置编码）** 是近年来非常流行的相对位置编码方法，被 LLaMA、GLM 等主流大模型采用。

**RoPE 的核心思想**是：**将位置信息编码为旋转矩阵，在计算注意力时显式地融入相对位置**。

对于二维子空间，RoPE 的旋转矩阵为：

$$\mathbf{R}_\theta^m = \begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix}$$

对于 $d$ 维空间，RoPE 将向量两两分组，每组应用不同频率的旋转。

**为什么 RoPE 有效？**

1. **位置编码与 Query/Key 融合**：通过旋转操作，位置信息直接融入了注意力分数的计算中，使得注意力分数天然包含相对位置信息。

2. **远程衰减特性**：两个 Token 之间的距离越远，其注意力分数越低（远程衰减），这符合语言的直觉——相近的词往往更有关系。

3. **高效计算**：旋转操作可以通过矩阵乘法高效实现，且不需要额外的位置嵌入参数。

### 代码实现

```python
def precompute_freqs_cis(dim, end, theta=10000.0, device='cpu'):
    """
    预计算旋转位置编码所需的频率
    
    参数:
        dim: 嵌入维度（必须是偶数）
        end: 最大序列长度
        theta: 缩放因子，默认 10000
    """
    # 计算频率: 1 / (theta^(2i/dim))
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    
    # 生成位置索引
    t = torch.arange(end, device=device)
    
    # 外积得到位置-频率矩阵
    freqs = torch.outer(t, freqs)  # (seq_len, dim/2)
    
    # 计算复数形式: e^(i*m*theta) = cos + i*sin
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # 极坐标形式
    
    return freqs_cis

def rotate_half(x):
    """
    将向量按维度分成两半，后一半取负后与前一半拼接
    实现旋转效果
    """
    # x: (..., dim)
    x1 = x[..., :x.shape[-1] // 2]  # 前半部分
    x2 = x[..., x.shape[-1] // 2:]  # 后半部分
    return torch.cat([-x2, x1], dim=-1)

def apply_rotary_pos_emb(q, k, freqs_cis):
    """
    将旋转位置编码应用到 Q 和 K
    
    参数:
        q, k: (batch, num_heads, seq_len, head_dim)
        freqs_cis: (seq_len, head_dim//2) 复数张量
    """
    # reshape q, k 以便与复数相乘
    # (batch, heads, seq_len, head_dim) -> (batch, heads, seq_len, head_dim/2, 2) -> 复数
    batch_size, num_heads, seq_len, head_dim = q.shape
    
    # 将 freqs_cis 扩展到与 q, k 相同的形状
    # freqs_cis: (seq_len, head_dim//2) -> (1, 1, seq_len, head_dim//2)
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(0)
    
    # 重塑 q, k 为复数格式
    q_complex = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
    k_complex = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
    
    # 应用旋转（复数乘法）
    q_rotated = torch.view_as_real(q_complex * freqs_cis).flatten(-2)
    k_rotated = torch.view_as_real(k_complex * freqs_cis).flatten(-2)
    
    return q_rotated.type_as(q), k_rotated.type_as(k)

class RotaryEmbedding(nn.Module):
    """
    RoPE 旋转位置编码模块
    """
    def __init__(self, dim, max_seq_len=2048, theta=10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.freqs_cis = None
    
    def forward(self, seq_len, device='cpu'):
        # 生成或返回预计算的频率
        if self.freqs_cis is None or seq_len > self.max_seq_len:
            self.freqs_cis = precompute_freqs_cis(
                self.dim, 
                max(seq_len, self.max_seq_len),
                self.theta,
                device
            )
        return self.freqs_cis[:seq_len]
```

### RoPE 在注意力中的应用

```python
class RoPEMultiHeadAttention(nn.Module):
    """
    使用 RoPE 的多头注意力
    注意：RoPE 本身提供了位置信息，因此不需要额外的位置编码
    """
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.rope = RotaryEmbedding(d_model // num_heads)
    
    def forward(self, q, k, v):
        batch_size, seq_len, _ = q.shape
        
        # 标准注意力投影（不包含位置编码）
        Q = self.attn.W_q(q)
        K = self.attn.W_k(k)
        V = self.attn.W_v(v)
        
        # 分割多头
        Q = self.attn.split_heads(Q, batch_size)
        K = self.attn.split_heads(K, batch_size)
        V = self.attn.split_heads(V, batch_size)
        
        # 应用 RoPE
        freqs_cis = self.rope(seq_len, q.device)
        Q, K = apply_rotary_pos_emb(Q, K, freqs_cis)
        
        # 后续的标准注意力计算...
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.attn.d_k)
        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, V)
        
        # 合并多头并投影
        attention_output = attention_output.permute(0, 2, 1, 3).contiguous()
        attention_output = attention_output.view(batch_size, -1, self.attn.d_model)
        
        return self.attn.W_o(attention_output), attention_weights
```

### 易错点

**陷阱一：维度必须是偶数。** RoPE 将向量两两分组，如果维度是奇数，最后一个维度无法配对，导致实现错误。确保 `d_model` 或 `head_dim` 为偶数。

**陷阱二：混淆 RoPE 与其他位置编码。** 如果模型已经使用了其他位置编码（如 Sinusoidal），不应再叠加 RoPE，否则会导致位置信息混乱。

**陷阱三：旋转方向的一致性。** 在应用旋转时，必须确保 Query 和 Key 使用相同的旋转频率。如果不一致，注意力计算会出错。

---

## 总结与进阶路标

本课我们深入学习了 Transformer 的三个核心机制：**多头注意力**通过并行计算多个注意力头提升了模型的表达能力；**因果掩码**确保了自回归模型训练时不会泄露未来信息；**位置编码**为注意力机制补充了位置感知能力，其中 RoPE 以其优雅的旋转方式成为现代大模型的主流选择。

**进阶学习路径**：
- 想深入理解 RoPE 的数学证明，可以阅读 [Su et al., 2022] 原始论文
- 想了解更高效的位置编码变体，如 [Press et al., 2021] 的 ALiBi（线性偏置）方法
- 想实践长上下文建模，可以研究 KV Cache 优化与位置编码外推技术

这些进阶内容将帮助你更好地理解现代 LLM 的设计与优化。