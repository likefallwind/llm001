## 3.1 原始语料清洗：质量是一切的基础

训练大语言模型的第一步，往往不是模型架构，而是数据的「基本面」。Garbage in, garbage out——如果语料中充斥着重复内容、错误编码和无关噪声，再精妙的模型架构也救不回来。数据清洗是整个流程中工程量最大、却又最容易被低估的一环。

### 去重策略：精确匹配与模糊去重

**概念解释**：去重的目标是消除数据中的冗余。最基础的方式是**精确去重**——对整条文本或固定长度的滑动窗口做 MD5/SHA 哈希，将哈希值相同的记录只保留一份。这种方法速度极快，适合处理数十 GB 级别的语料。但它的局限在于无法处理「近似重复」（比如只在句末多个句号）的情况。对于这种情况，**MinHash/SimHash 等模糊去重**技术通过将文本映射为签名向量，计算 Jaccard 相似度或海明距离来识别近似重复。

<!-- SLIDE_BREAK -->

**示例代码**：

```python
import hashlib

def exact_dedup_by_hash(text: str, chunk_size: int = 128) -> str:
    """滑动窗口哈希精确去重：按固定长度切分文本并哈希"""
    hash_set = set()
    seen_chunks = 0

    for i in range(0, len(text) - chunk_size + 1, chunk_size // 2):  # 步长为窗口一半以防漏检
        chunk = text[i:i + chunk_size]
        chunk_hash = hashlib.md5(chunk.encode('utf-8')).hexdigest()
        if chunk_hash in hash_set:
            seen_chunks += 1
        hash_set.add(chunk_hash)

    return None if seen_chunks > len(hash_set) * 0.8 else text  # 超过阈值判定为高重复

# 模糊去重可用 simhash-py 等库，思路相近：计算签名→分桶→在桶内比对
```

**易错点**：去重粒度选得太粗（整篇文档）会漏掉大量段落级重复；选得太细（单字）又会让合法内容被误判。很多工程事故源于「去重阈值没对齐」——训练集和验证集用了不同的去重配置，导致数据分布偏移。建议对去重前后的数据量做统计报告（重复率、来源分布），作为数据质量的基线记录。

<!-- SLIDE_BREAK -->

### 格式标准化与噪声过滤

**概念解释**：原始语料来源五花八门：网页爬取数据往往混有 HTML 标签和广告脚本，社交媒体数据充满 emoji 和特殊符号，电子书可能有扫描 OCR 错误。格式标准化的核心是将异构数据转化为统一的纯文本格式，同时过滤掉质量明显低下的内容。

**常见处理步骤**：

1. **编码统一**：将 GBK、Latin-1 等非 UTF-8 编码的文本统一转换，超出 Unicode 范围的单字符替换为占位符。
2. **HTML/标记清除**：用正则或 BeautifulSoup 剥离标签，但要注意保留 Markdown 等格式语义的合理部分。
3. **长度过滤**：极短文本（少于 20 字符）可能是片段噪声；极长文本（超过几万字符）可能包含非结构化内容，需根据场景决定截断或拆分。
4. **统计异常过滤**：统计词长分布、字符分布，超出统计意义下显著偏离预期的样本标记为可疑。

<!-- SLIDE_BREAK -->

**示例代码**：

```python
import re

def normalize_html(text: str) -> str:
    # 移除 HTML 标签但尝试保留其中纯文本内容
    # 先尝试提取 body 类标签内的内容
    body_match = re.search(r'<body[^>]*>(.*?)</body>', text, re.DOTALL | re.IGNORECASE)
    content = body_match.group(1) if body_match else text

    # 通用标签剥离：script、style、nav 等非内容区域直接丢弃
    for tag in ['script', 'style', 'nav', 'footer', 'header']:
        content = re.sub(rf'<{tag}[^>]*>.*?</{tag}>', '', content, flags=re.DOTALL | re.IGNORECASE)

    # 合并空白字符，保留换行语义
    text = re.sub(r'<br\s*/?>', '\n', content, flags=re.IGNORECASE)
    text = re.sub(r'</p>', '\n\n', text, flags=re.IGNORECASE)
    text = re.sub(r'<[^>]+>', '', text)  # 剩余标签全部移除
    text = re.sub(r'\n{3,}', '\n\n', text)  # 超过两个连续换行合并

    return text.strip()

def quality_filter(text: str, min_len: int = 50, max_len: int = 50000) -> bool:
    """质量过滤：长度、字符分布、可读性"""
    if len(text) < min_len or len(text) > max_len:
        return False
    # 过滤掉超过 30% 为特殊符号的文本
    special_ratio = sum(1 for c in text if not c.isalnum() and c not in ' \n\t') / max(len(text), 1)
    if special_ratio > 0.3:
        return False
    return True
```

**易错点**：标准化过程中容易「过度清洗」——把 Markdown 代码块中的 `<`、`>` 等符号替换掉，导致代码语料失效。建议对不同类型内容（通用文本、代码、数学公式）分别设计清洗规则，而不是用同一套管线处理所有数据。此外，中文文本需要额外处理全角/半角转换、繁简转换等细节。

<!-- SLIDE_BREAK -->

## 3.2 分词器原理：从词到子词的范式转变

分词（Tokenization）将连续的字符序列切分为模型可处理的离散单元。它既决定了模型的「词汇分辨率」，也直接影响序列长度和计算成本。

### 词级别 vs 子词级别：为何必须走向子词

**概念解释**：**词级别（Word-level）分词**将每个独立英文单词作为一个 token，中文则按词切分。它的优势是语义清晰、可解释性强，但致命缺陷是词汇表巨大（英语语料中不重复词数轻易超过十万），且无法处理未登录词（OOV）——一旦遇到训练时未见过的单词，模型只能用一个通用 `<UNK>` 符号替代，信息完全丢失。

**子词级别（Subword-level）分词**的核心理念是：语言的最小意义单元不一定是完整单词，而可以是常见的字符组合（如 `ing`、`un`、`官`）。它通过统计学习方法让词汇表自动学习到「既不太大、也不太小」的切分粒度。常见的子词方法包括 BPE（Byte Pair Encoding）、WordPiece（BERT 使用）和 SentencePiece（可处理多语言混合，无需空格分词）。

**词汇表设计的影响**：词汇表大小（vocab size）是一个关键的超参。通常 32000~50000 是 LLM 的常见选择。若 vocab 过小，每个 token 承载的平均信息量更高，序列更短，但分词覆盖不足会导致 OOV 增多；若 vocab 过大，embedding 矩阵参数量显著增加（V × d），并且小样本场景下每个词的出现频次降低，embedding 质量下降。

<!-- SLIDE_BREAK -->

**示例**：

```
词级别分词：
"unhappiness" → [<UNK>]  # 未登录词，直接丢失
"going" → ["going"]       # 作为一个整体

BPE 分词：
"unhappiness" → ["un", "happiness"]   # un 是常见前缀，happiness 是常见词
"going" → ["go", "ing"]               # ing 是常见后缀
```

**易错点**：中文分词容易陷入「简单粗暴按字切分」的陷阱。按字分词虽然避免了词表覆盖问题，但序列长度会爆炸（一个中文句子可能被切成 40-60 个 token，而按词或子词切分通常只需要 15-25 个）。中文 BPE 训练时，通常在原始字符级别之上通过合并统计来构建子词单元，所以不需要预先做分词预处理。SentencePiece 库默认对所有字符（包含中文）做 Unicode 编码后再 BPE，是目前处理多语言融合语料的推荐方案。

<!-- SLIDE_BREAK -->

## 3.3 BPE 算法详解：从词频统计到合并规则

BPE（Byte Pair Encoding，字节对编码）是一种基于贪心策略的子词分词算法，最初用于数据压缩，后被引入 NLP 领域。它的工作原理清晰、实现简洁，是理解所有现代 Tokenizer 的基础。

### BPE 的训练过程：四步走

**概念解释**：BPE 的训练本质是一个「迭代合并高频字符对」的过程。给定语料库后，算法执行以下步骤：

1. **词频统计**：将语料中每个单词按字符拆分为单元序列（末尾加 `</w>` 表示词尾），统计每个单词的出现次数。
2. **构建基础词汇表**：初始词汇 = 所有单字符 + `</w>` 标记。
3. **迭代合并**：统计所有相邻单元对（如 `"t"+"o"`、`"o"+"p"`) 的出现频率；每次选出频率最高的一对，将其合并为一个新单元（如 `"to"`）；将新单元加入词汇表；重复上述过程直到达到目标词汇表大小。
4. **编码与解码**：编码时，将单词从左到右贪心地匹配最长可识别的单元；解码时，将所有子词拼接，按 `</w>` 恢复词边界（词内无空格）。

<!-- SLIDE_BREAK -->

**示例**：

```
语料：
"low" (5次), "lower" (2次), "lowest" (2次), "best" (3次)

Step 1: 词频拆分
"l o w </w>" ×5, "l o w e r </w>" ×2, "l o w e s t </w>" ×2, "b e s t </w>" ×3

Step 2: 统计相邻对频率
"o"+"w": 9次（最高） → 合并为 "ow"
"e"+"s": 4次 → 合并为 "es"
"e"+"r": 2次 → 合并为 "er"

Step 3: 更新词汇表后继续合并
"ow"+"e": 继续合并...

最终词汇表可能包含：l, o, w, er, ow, es, t, </w>, b, ...
编码结果：
"low" → [l, ow, </w>]
"lower" → [l, ow, er, </w>]
```

<!-- SLIDE_BREAK -->

**示例代码（简化实现）**：

```python
from collections import Counter, defaultdict

def train_bpe(corpus: list[str], vocab_size: int) -> dict[str, int]:
    """简化的 BPE 训练过程"""
    # Step 1: 词频拆分，初始化词汇表为所有字符
    vocab = set()
    word_freqs = Counter()
    for text in corpus:
        words = text.split()  # 假设空格分词后的词列表
        for word in words:
            vocab.update(word)
            word_freqs[word] += 1

    # 将每个词拆分为字符序列，末尾加 EOS
    splits = {word: list(word) + ['</w>'] for word in word_freqs}

    # Step 2: 迭代合并
    while len(vocab) < vocab_size:
        pair_freqs = Counter()
        for word, chars in splits.items():
            # 统计相邻对频率
            for i in range(len(chars) - 1):
                pair = (chars[i], chars[i + 1])
                pair_freqs[pair] += word_freqs[word]

        if not pair_freqs:
            break
        # 选取频率最高的 pair
        best_pair = pair_freqs.most_common(1)[0][0]
        vocab.add(''.join(best_pair))

        # 更新 splits：合并所有该 pair
        new_splits = {}
        for word, chars in splits.items():
            new_chars = []
            i = 0
            while i < len(chars):
                if i < len(chars) - 1 and (chars[i], chars[i + 1]) == best_pair:
                    new_chars.append(''.join(best_pair))
                    i += 2
                else:
                    new_chars.append(chars[i])
                    i += 1
            new_splits[word] = new_chars
        splits = new_splits

    return vocab

def encode_bpe(text: str, merges: list[tuple]) -> list[str]:
    """给定合并规则列表，对文本进行 BPE 编码"""
    tokens = list(text) + ['</w>']
    for merge_rule in merges:
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == merge_rule:
                new_tokens.append(''.join(merge_rule))
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens
    return tokens

# 使用示例：实际项目中推荐直接使用 tokenizers 库（Rust 实现，高性能）
# from tokenizers import Tokenizer, models, trainers
# tokenizer = Tokenizer(models.BPE())
# trainer = trainers.BpeTrainer(vocab_size=50000, min_frequency=2)
```

**易错点**：BPE 训练后生成的词汇表是无序的「集合」，真正的编码顺序由合并规则文件（`merges.txt`）决定——每行描述一次合并操作，文件中的行顺序即合并的先后顺序。编码时必须严格按照这个顺序贪心匹配，否则结果不一致。另一个常见错误是在编码前未将词汇表按长度从长到短排序，导致短词优先匹配而「吃掉」本该属于长词前缀的部分。实际使用中推荐直接调用 `transformers` 或 `tokenizers` 库的高层 API，而非从零实现。

<!-- SLIDE_BREAK -->

## 3.4 PyTorch DataLoader 实战：高效数据流水线

模型训练是数据吞吐的密集型任务。PyTorch 的 `Dataset` + `DataLoader` 机制是构建高效数据流水线的标准方案，理解其内部工作原理对避免训练瓶颈至关重要。

### Dataset 与 __getitem__ 的惰性设计

**概念解释**：PyTorch 要求自定义 Dataset 实现两个方法：`__len__` 返回数据集大小，`__getitem__` 按索引返回单条样本。关键设计原则是**惰性加载（lazy loading）**——`__getitem__` 中不应做完整的预处理（如实时解码、实时分词），而应只做低成本的数据读取（文件指针偏移、内存反序列化），把复杂预处理留给 `collate_fn` 或在 `__getitem__` 中做有缓存的预处理。

对于 LLM 训练，典型做法是将预处理好的数据序列存储为 `.bin` 格式的 NumPy array 或 memory-mapped file，运行时直接按索引切片读取，避免每次都解析原始文本。

<!-- SLIDE_BREAK -->

**示例代码**：

```python
import numpy as np
import torch
from torch.utils.data import Dataset

class LMTextDataset(Dataset):
    """内存映射的 LLM 预训练数据集"""

    def __init__(self, data_path: str, seq_len: int = 2048):
        # 使用 memory-mapped 避免将整个数据加载到内存
        self.data = np.memmap(data_path, dtype=np.uint32, mode='r')
        self.seq_len = seq_len

    def __len__(self):
        # 有效样本数 = 总token数 - 每个样本需要的长度
        return len(self.data) - self.seq_len

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        返回 input_ids 和 labels，GPT 风格训练中 labels = input_ids shifted
        实际实现可随机选取起始位置而非固定对齐
        """
        input_ids = torch.from_numpy(
            self.data[idx:idx + self.seq_len].astype(np.int64)
        )
        labels = input_ids.clone()  # 因果语言模型：标签即为输入
        return {
            'input_ids': input_ids,
            'labels': labels
        }
```

<!-- SLIDE_BREAK -->

### collate_fn 与自定义批处理

**概念解释**：`collate_fn` 是 DataLoader 在收集多个 `__getitem__` 结果后执行的回调函数。它的核心作用是：将不同长度的样本填充（padding）到同一长度，构造批次张量，并可在此处进行分词、标准化等批级预处理。默认的 `default_collate` 会将 tensor 堆叠、numpy 转为 tensor，但对于变长文本和特殊需求，需要自定义。

**示例代码**：

```python
from torch.utils.data import DataLoader

def lm_collate_fn(batch: list[dict]) -> dict[str, torch.Tensor]:
    """语言模型批次整理函数"""
    # 简单场景：所有样本长度已统一（在 Dataset 中处理过）
    input_ids = torch.stack([item['input_ids'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    return {'input_ids': input_ids, 'labels': labels}

# 配置 DataLoader
dataloader = DataLoader(
    dataset=LMTextDataset('./train.bin'),
    batch_size=32,
    shuffle=True,
    num_workers=4,          # 多进程预取，核心参数
    pin_memory=True,        # 将数据加载到 GPU pinned memory，加速传输
    prefetch_factor=2,     # 每个 worker 预取多少批次
    persistent_workers=True,  # 跨 epoch 保持 worker 进程，避免重启开销
    drop_last=True          # 丢弃最后一个不完整批次，避免填充开销
)
```

<!-- SLIDE_BREAK -->

### 多进程预取与性能陷阱

**概念解释**：`num_workers > 0` 会启动多个子进程并行读取数据，是 DataLoader 性能优化的关键。但有几个常见陷阱需要注意：

- **GIL 锁**：Python 的 GIL 限制了多线程的并行计算，但 I/O 操作（读写磁盘、网络请求）释放 GIL，因此 DataLoader 的多进程策略能有效绕过 GIL 限制，实现真正的并行。
- **共享状态 vs 独立状态**：每个 worker 进程有独立的 Python 解释器，Dataset 实例会被复制。保持 Dataset 无状态（不在 `__init__` 中缓存大量数据）避免内存翻倍。
- **Worker 崩溃恢复**：某 worker 进程崩溃时 DataLoader 会静默卡住，需要设置 `worker_init_fn` 来捕获异常并打印日志。

**易错点**：最常见的性能问题是数据加载速度跟不上 GPU 计算速度——即 DataLoader 成为「瓶颈」。表现为 GPU 利用率周期性下降（每个 epoch 开始时需要预取数据）。解决方案：增加 `num_workers`、启用 `pin_memory`、使用 `persistent_workers`；如果数据量不大，预先将数据全部加载到 GPU 或使用 `torch.inference_mode()` 避免重复数据传输。对于超大语料（TB 级别），内存映射 + 多进程是标准方案。

<!-- SLIDE_BREAK -->

> **进阶路标**：BPE 的词汇表大小选择有系统的信息论依据，可参考《Neural Machine Translation of Rare Words with Subword Units》（Sennrich et al., 2016）。多语言 Tokenizer 训练推荐阅读 SentencePiece 论文和 tokenizers 库文档。数据工程更深入的话题（去重质量评估、数据来源追溯、清洗流水线可复现性）可参考 OpenWebText、The Pile 等公开数据集的技术报告。