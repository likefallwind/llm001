# 第 1 课 · 语言模型基础：从概率定义到自回归建模

<think>用户要求我为一个 LLM 课程撰写详细讲义 handout.md。这是一个技术讲义，需要：

1. 纯 Markdown 格式
2. 用 ## 分节
3. 聚焦 2-3 个核心概念
4. 每个概念配：概念解释 + 示例（必要时含示意代码）+ 易错点
5. 篇幅 1500-2500 字
6. 讲给入门开发者
7. 点明「你马上会在本课项目里用到它」
8. 底层原理与进阶内容只给路标
9. 不包含一级标题（因为系统会自动写入课程标题）
10. 不包含「项目」「实战」类小节
11. 全部使用中文

课程内容是关于语言模型基础的，包括：
- 1.1 语言模型概率定义：链式法则与联合概率分解
- 1.2 评估指标：困惑度（Perplexity）的数学推导与实践解读
- 1.3 N-gram 模型回顾：平滑技术与长距离依赖的局限
- 1.4 神经语言模型：分布式词表示与端到端学习的革命性意义

我需要将这些内容组织成 2-3 个核心概念模块，每个模块包含概念解释、示例和易错点。

让我规划一下结构：


1. **语言模型的核心：概率定义与链式法则** - 涵盖 1.1 和部分 1.4
2. **困惑度：评估语言模型的标准** - 涵盖 1.2
3. **从 N-gram 到神经网络：语言模型的演进** - 涵盖 1.3 和 1.4

这样可以聚焦在三个核心概念上。开始撰写详细的讲义内容，确保内容充实、易懂，并包含代码示例和实践提示。

在撰写过程中需要突出关键点：语言模型本质上是在计算文本的概率分布，通过链式法则可以将联合概率分解为条件概率的乘积；困惑度作为评估指标衡量模型对测试数据的拟合程度；N-gram 虽然简单直接，但受限于上下文窗口大小，而神经语言模型采用分布式表示来突破这一局限，实现端到端的训练方式。
</think>



## 语言模型是什么：概率视角下的文本生成

### 核心概念

语言模型（Language Model，LM）的本质是一个概率分布模型。给定一个词序列，语言模型计算这个序列出现的概率，或者在已知前文的条件下，预测下一个词出现的概率。

如果我们用 $w_1, w_2, ..., w_n$ 表示一句话中的 $n$ 个词，语言模型的核心任务是计算：

$$P(w_1, w_2, ..., w_n)$$

这就是整个句子的联合概率分布。它告诉我们，看到这样一串词按这个顺序排列的「自然程度」有多高。

### 链式法则：拆解联合概率

直接计算整个句子的概率是很困难的。幸运的是，我们可以用**链式法则**（Chain Rule）把它分解成一系列条件概率的乘积：

$$P(w_1, w_2, ..., w_n) = P(w_1) \cdot P(w_2|w_1) \cdot P(w_3|w_1, w_2) \cdot ... \cdot P(w_n|w_1, ..., w_{n-1})$$

这个分解的意义在于：我们不需要直接预测整个句子，只需要逐个预测每个词在**给定前文**的条件下的概率。

这就引出了**自回归（Autoregressive）建模**的核心思想——当前时刻的输出取决于所有历史信息：

$$P(w_t | w_1, ..., w_{t-1})$$

这正是 GPT 系列模型使用的范式，也是你接下来实现语言模型的基础框架。

### 示例：一句话的概率如何计算

假设我们要计算「今天天气真好」这句话的概率：

$$P(\text{今},\text{天},\text{天},\text{气},\text{真},\text{好}) = P(\text{今}) \times P(\text{天}|\text{今}) \times P(\text{天}|\text{今},\text{天}) \times P(\text{气}|\text{今},\text{天},\text{天}) \times ...$$

- $P(\text{今})$ 是「今」作为句子开头的概率
- $P(\text{天}|\text{今})$ 是在已知「今」之后出现「天」的概率
- 以此类推

直观上，一句「今天天气真好」的概率应该远高于「今天好真天气」——后者几乎不会出现，因为每个词的条件概率在给定不合理的上文时会变得极小。

### 关键代码示意

```python
# 语言模型的核心计算逻辑（伪代码）
def compute_sentence_probability(sentence, model):
    """
    输入: sentence = ["今", "天", "天", "气", "真", "好"]
    输出: 这句话的联合概率 P(w1, w2, ..., wn)
    """
    log_prob = 0.0
    
    # 链式法则分解
    for t in range(len(sentence)):
        # 历史上下文
        context = sentence[:t]  
        # 当前词
        current_word = sentence[t]  
        # 计算条件概率 P(wt | w1, ..., w{t-1})
        prob = model.get_probability(current_word, context)
        # 用对数概率避免下溢
        log_prob += math.log(prob)
    
    return math.exp(log_prob)
```

> **你马上会在本课项目里用到它**：你将在项目里实现这个概率计算逻辑，用来评估模型生成的句子是否「像人话」。

### 易错点

**混淆「条件概率」和「联合概率」**：初学者容易把 $P(w_t | w_{<t})$ 和 $P(w_1, ..., w_t)$ 混为一谈。前者是**预测**下一个词，后者是**整句话**的概率。训练时我们优化条件概率的对数似然，但评估时我们计算的是整个句子的联合概率（困惑度）。

**忽视对数空间**：多个小于 1 的概率相乘会迅速趋近于零，导致数值下溢。在代码中始终使用对数概率（log-probability）进行累加，最后再 exp 回来。

---

## 困惑度：评估语言模型的核心指标

### 核心概念

**困惑度（Perplexity，PPL）** 是评估语言模型质量最常用的指标。它本质上衡量的是模型对测试数据的「不确定度」——模型预测下一个词时，平均有多少个词需要「纠结」。

困惑度的数学定义：

$$\text{Perplexity} = 2^{-\frac{1}{N} \sum_{i=1}^{N} \log_2 P(w_i | w_{<i})}$$

其中 $N$ 是测试集中词的总数。这个公式来自信息论，与交叉熵（Cross Entropy）密切相关：

$$\text{Perplexity} = 2^{\text{CrossEntropy}}$$

### 如何理解困惑度

困惑度的直观含义可以用「选择题」来理解：

- 困惑度 = **2**：模型在每一步只需要在 2 个等概率的词中做选择（相当于抛硬币）
- 困惑度 = **10**：模型在每一步需要在 10 个等概率的词中做选择
- 困惑度 = **100**：模型需要从 100 个候选词中猜，模型很不确定

困惑度越**低**，模型越好。理想情况下（完美预测），困惑度等于 1。

### 数学推导：从交叉熵到困惑度

交叉熵衡量的是真实分布 $p$ 与预测分布 $q$ 之间的差异：

$$H(p, q) = -\frac{1}{N} \sum_{i=1}^{N} \sum_{w} p(w|w_{<i}) \log_2 q(w|w_{<i})$$

当测试集的**真实分布** $p$ 就是由数据本身决定时，上式简化为：

$$H = -\frac{1}{N} \sum_{i=1}^{N} \log_2 P(w_i | w_{<i})$$

这就是我们用于计算困惑度的交叉熵。取 2 的幂次得到困惑度：

$$\text{PPL} = 2^{H} = \left( \prod_{i=1}^{N} \frac{1}{P(w_i | w_{<i})} \right)^{\frac{1}{N}}$$

连乘的形式解释了为什么叫「困惑」——它像是所有条件概率的倒数的几何平均，衡量了模型预测的「平均分叉数」。

### 示例代码

```python
import math

def calculate_perplexity(test_data, model):
    """
    计算测试集上的困惑度
    
    参数:
        test_data: List[str], 词序列列表
        model: 实现 get_probability(word, context) 的语言模型
    返回:
        float: 困惑度值
    """
    total_log_prob = 0.0
    total_words = 0
    
    for sentence in test_data:
        words = sentence  # 假设已经是词列表
        for t in range(len(words)):
            context = words[:t]
            word = words[t]
            prob = model.get_probability(word, context)
            # 使用对数概率避免下溢
            total_log_prob += math.log(prob, 2)
            total_words += 1
    
    # 交叉熵
    cross_entropy = -total_log_prob / total_words
    # 困惑度
    perplexity = 2 ** cross_entropy
    
    return perplexity
```

### 易错点

**困惑度不是准确率**：困惑度 10 不意味着模型有 10% 的准确率。它只说明模型每一步平均要「猜」10 个选项。困惑度越低越好，但它是一个相对的、内部的一致性指标，不直接等同于下游任务的表现。

**不同底数的困惑度不可比较**：如果使用自然对数（ln）而非以 2 为底，对数概率的数值会不同，导致困惑度数值也不同。比较模型时务必确保使用相同的底数（通常取 2 或自然对数 e，但需保持一致）。

**分母是 token 数不是句子数**：计算交叉熵时，$N$ 是测试集中**所有 token 的总数**，不是句子数。一句长句和十句短句的困惑度计算方式可能完全不同。

> **你马上会在本课项目里用到它**：你将在项目里用困惑度评估你的语言模型在测试集上的表现，从而判断模型学得好不好。

---

## 从 N-gram 到神经网络：语言模型的技术演进

### 核心概念

语言模型的发展经历了两个主要阶段：**统计语言模型时代**（以 N-gram 为代表）和**神经语言模型时代**（以 Word2Vec 和循环神经网络为代表）。

两者的根本区别在于**如何表示和利用上下文**。

### N-gram 模型：基于计数的朴素方法

N-gram 模型是最简单的语言模型。它假设第 $t$ 个词的概率只与前面 $N-1$ 个词有关：

$$P(w_t | w_1, ..., w_{t-1}) \approx P(w_t | w_{t-N+1}, ..., w_{t-1})$$

当 $N=2$ 时是 bigram，只看前一个词；当 $N=3$ 时是 trigram，看前两个词。

**训练方式**很简单：统计语料库中 N-gram 的出现频率，然后用最大似然估计计算条件概率：

$$P(w_t | w_{t-1}) = \frac{\text{Count}(w_{t-1}, w_t)}{\text{Count}(w_{t-1})}$$

```python
# N-gram 模型训练（简化示例）
from collections import defaultdict
import math

class NgramModel:
    def __init__(self, n):
        self.n = n
        # 存储 (context, word) -> count
        self.ngram_counts = defaultdict(lambda: defaultdict(int))
        # 存储 context -> total_count
        self.context_counts = defaultdict(int)
    
    def train(self, corpus):
        """训练：统计词频"""
        for sentence in corpus:
            words = ["<s>"] * (self.n - 1) + sentence + ["</s>"]
            for i in range(self.n - 1, len(words)):
                context = tuple(words[i - self.n + 1:i])
                word = words[i]
                self.ngram_counts[context][word] += 1
                self.context_counts[context] += 1
    
    def get_prob(self, word, context):
        """计算 P(word | context)"""
        context = tuple(context[-(self.n - 1):])
        count = self.ngram_counts[context][word]
        total = self.context_counts[context]
        # 平滑处理避免零概率
        return (count + 0.1) / (total + 0.1 * len(self.ngram_counts[context]))
```

**平滑技术**是 N-gram 的关键技术之一。因为语言中有大量未在训练语料中出现的 N-gram，直接用最大似然估计会给这些情况分配零概率。常用方法包括拉普拉斯平滑、Add-k 平滑和 Kneser-Ney 平滑等。

**致命缺陷**：N-gram 只能利用最近 $N-1$ 个词的局部上下文。当 $N$ 增大时，数据稀疏问题急剧恶化；当需要建模长距离依赖时，N-gram 完全无能为力。

### 神经语言模型：分布式表示的革命

神经语言模型（Nerual Language Model）用**神经网络**替代了查表式的计数方法，带来两个根本性突破：

**1. 分布式词表示（Word Embedding）**

不再把每个词当作独立的符号（one-hot 向量），而是用一个稠密的低维向量（embedding）来表示词：

```python
# 词嵌入的简单理解
import torch
import torch.nn as nn

vocab_size = 10000
embedding_dim = 256

# 词嵌入层
embedding = nn.Embedding(vocab_size, embedding_dim)

# 输入: 词在词典中的索引
word_index = torch.tensor([42])  # 假设 "hello" 的索引是 42

# 输出: 256 维的稠密向量
vector = embedding(word_index)  # shape: [1, 256]
```

相似语义的词在向量空间中距离更近。这解决了 **数据稀疏** 问题：即使某个特定的 N-gram 从未出现，模型仍可以通过学习词之间的语义关系来泛化。

**2. 端到端学习**

N-gram 需要人工设计平滑策略，而神经网络语言模型通过反向传播和梯度下降，直接从原始语料中学习输入到输出的映射。模型的所有参数（包括词嵌入层）一起优化，目标只有一个：**最小化困惑度（或最大化对数似然）**。

### 技术演进脉络

| 特性 | N-gram | 神经语言模型 |
|------|--------|-------------|
| 上下文表示 | 离散计数，局部 | 连续向量，全局 |
| 长距离依赖 | 完全受限 | 理论可建模（实际取决于架构） |
| 未登录词处理 | 平滑勉强调和 | 自然泛化 |
| 参数量 | 小（但存储计数表大） | 大（集中在嵌入层） |

**进阶路标**：循环神经网络（RNN）通过隐藏状态传递历史信息；长短期记忆网络（LSTM）和门控循环单元（GRU）解决了 RNN 的梯度消失问题；Transformer 通过自注意力机制彻底打破了距离限制。这些内容将在后续课程中展开。

### 易错点

**混淆「词嵌入的维度」和「词向量的语义质量」**： embedding_dim=512 不一定比 128 好，更大的维度带来更多参数，需要更多数据训练。维度是超参数，取决于任务规模和数据量。

**忽视上下文窗口之外的依赖**：即使是神经语言模型，如果架构设计不当（如 N-gram 式的滑动窗口），仍然无法捕获长距离依赖。选择合适的模型架构（如 Transformer）对于现代 NLP 任务至关重要。

**忘记归一化**：神经网络输出的是未归一化的 logit，需要通过 softmax 转换为概率分布。训练时用 CrossEntropyLoss 自动处理，但自己实现时别忘了这一步。

> **你马上会在本课项目里用到它**：你将实现一个基于神经网络的语言模型，使用词嵌入表示词汇，用端到端的方式训练，并最终用困惑度评估模型表现。这是从「数数」到「学习」的质的飞跃。