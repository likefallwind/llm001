"""
BPE (Byte Pair Encoding) 分词器实现

BPE 是一种基于频率的子词分词算法，通过迭代合并最高频的字符对来构建词汇表。
主要优点：
1. 能够处理任意未见过的词汇（通过子词组合）
2. 词汇表大小可控
3. 对拼写错误和变体有一定的鲁棒性

本模块包含简化版的 BPE 实现，适合教学和理解原理。
"""

import re
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple


class SimpleBPETokenizer:
    """
    简化版 BPE 分词器

    使用字符级别的合并规则，将文本编码为 subword token 序列。
    """

    def __init__(self, vocab_size: int = 8000):
        """
        初始化分词器

        Args:
            vocab_size: 目标词汇表大小（包含基础字符 + 合并规则）
        """
        self.vocab_size = vocab_size
        self.vocab: Dict[str, int] = {}      # token -> id
        self.reverse_vocab: Dict[int, str] = {}  # id -> token
        self.merges: List[Tuple[str, str]] = []   # 合并规则列表
        self._is_trained = False

    def _get_stats(self, word_counts: Counter) -> Dict[Tuple[str, str], int]:
        """
        统计所有字符对的出现频率

        Args:
            word_counts: 词频统计，格式为 {word: count}

        Returns:
            字符对频率字典，格式为 {(char1, char2): count}
        """
        # TODO: 遍历所有词，统计每个词内部相邻字符对的频率
        # 例如 "hello" 有字符对: (h,e), (e,l), (l,l), (l,o)
        pass

    def _merge_pair(
        self,
        pair: Tuple[str, str],
        word_counts: Counter
    ) -> Counter:
        """
        合并所有词中的指定字符对

        Args:
            pair: 要合并的字符对，如 ('e', 'l')
            word_counts: 词频统计

        Returns:
            合并后的词频统计
        """
        # TODO: 实现字符对合并逻辑
        # 例如: {'hell o': 2} 合并 ('l', 'l') 后变为 {'he ll o': 2}
        # 提示：使用 replace 将相邻的 pair 替换为合并后的新字符
        pass

    def train(self, texts: List[str], verbose: bool = True):
        """
        训练 BPE 分词器

        迭代地合并最高频的字符对，直到达到目标词汇表大小。

        Args:
            texts: 训练文本列表
            verbose: 是否打印训练进度
        """
        # 第一步：初始化基础词汇表（所有单字符）
        # TODO: 统计语料中出现的所有字符，构建基础词汇表
        # 每个字符初始化为 vocab 中的一个 token
        pass

        # 将文本转换为字符级别的表示
        # TODO: 将每个文本按字符分割，并添加 </w> 标记词边界
        # 例如 "hello" -> ['h', 'e', 'l', 'l', 'o', '</w>']
        word_counts = Counter()

        # 第二步：迭代合并字符对
        # TODO: 实现主要的 BPE 训练循环
        # 循环直到达到 vocab_size 或没有可合并的字符对
        #   1. 统计所有字符对的频率
        #   2. 找出频率最高的字符对
        #   3. 合并该字符对
        #   4. 添加新的 token 到词汇表
        #   5. 记录合并规则
        pass

        self._is_trained = True
        if verbose:
            print(f"训练完成！词汇表大小: {len(self.vocab)}")
            print(f"合并规则数量: {len(self.merges)}")

    def encode(self, text: str) -> List[int]:
        """
        将文本编码为 token ID 序列

        使用贪心策略，优先匹配最长的词汇表 token。

        Args:
            text: 输入文本

        Returns:
            token ID 列表
        """
        if not self._is_trained:
            raise RuntimeError("分词器尚未训练，请先调用 train() 方法")

        # TODO: 实现编码逻辑
        # 1. 将文本按字符分割，添加 </w> 标记词边界
        # 2. 贪心匹配：从左到右，优先使用最长匹配的 token
        # 3. 返回 token ID 列表
        pass

    def decode(self, token_ids: List[int]) -> str:
        """
        将 token ID 序列解码为文本

        Args:
            token_ids: token ID 列表

        Returns:
            解码后的文本
        """
        if not self._is_trained:
            raise RuntimeError("分词器尚未训练，请先调用 train() 方法")

        # TODO: 实现解码逻辑
        # 1. 将 token IDs 转换回 tokens
        # 2. 移除 </w> 标记
        # 3. 拼接为字符串
        pass

    def save(self, path: str):
        """保存分词器到文件"""
        import json
        data = {
            "vocab_size": self.vocab_size,
            "vocab": self.vocab,
            "merges": self.merges,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        """从文件加载分词器"""
        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab_size = data["vocab_size"]
        self.vocab = data["vocab"]
        self.merges = data["merges"]
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        self._is_trained = True


if __name__ == "__main__":
    # 简单的训练测试
    corpus = [
        "hello world",
        "hello there",
        "world of code",
        "code everywhere",
        "the world is vast",
    ]

    print("BPE 分词器训练测试")
    print("=" * 50)

    tokenizer = SimpleBPETokenizer(vocab_size=50)
    tokenizer.train(corpus, verbose=True)

    print("\n词汇表（前20个）:")
    for i, (token, idx) in enumerate(list(tokenizer.vocab.items())[:20]):
        print(f"  {idx}: '{token}'")

    print("\n编码测试:")
    test_texts = ["hello", "world", "hello world", "code"]
    for text in test_texts:
        tokens = tokenizer.encode(text)
        decoded = tokenizer.decode(tokens)
        print(f"  '{text}' -> {tokens} -> '{decoded}'")