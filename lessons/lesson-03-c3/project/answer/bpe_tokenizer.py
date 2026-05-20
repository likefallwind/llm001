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
        pairs: Dict[Tuple[str, str], int] = defaultdict(int)

        for word, freq in word_counts.items():
            # 将词转换为字符列表，末尾添加 </w> 标记
            chars = word.split()
            for i in range(len(chars) - 1):
                pairs[(chars[i], chars[i + 1])] += freq

        return pairs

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
        new_word_counts = Counter()
        bigram = ' '.join(pair)

        for word, freq in word_counts.items():
            # 在词中查找要合并的字符对并替换
            new_word = word.replace(bigram, ''.join(pair))
            new_word_counts[new_word] += freq

        return new_word_counts

    def train(self, texts: List[str], verbose: bool = True):
        """
        训练 BPE 分词器

        迭代地合并最高频的字符对，直到达到目标词汇表大小。

        Args:
            texts: 训练文本列表
            verbose: 是否打印训练进度
        """
        # 第一步：初始化基础词汇表（所有单字符）
        all_chars = set()
        for text in texts:
            all_chars.update(set(text))

        # 添加特殊token
        special_tokens = ['<unk>', '<pad>', '<s>', '</s>']
        all_chars.update(special_tokens)

        for idx, char in enumerate(sorted(all_chars)):
            self.vocab[char] = idx

        # 将文本转换为字符级别的表示
        word_counts = Counter()
        for text in texts:
            # 每个字符作为一个单元，末尾添加 </w> 标记词边界
            word = ' '.join(list(text) + ['</w>'])
            word_counts[word] += 1

        # 第二步：迭代合并字符对
        base_vocab_size = len(self.vocab)

        while len(self.vocab) < self.vocab_size:
            # 统计所有字符对的频率
            pairs = self._get_stats(word_counts)

            if not pairs:
                break

            # 找出频率最高的字符对
            best_pair = max(pairs, key=pairs.get)

            # 如果最高频率为1，停止合并
            if pairs[best_pair] < 2:
                break

            # 合并该字符对
            new_token = ''.join(best_pair)
            word_counts = self._merge_pair(best_pair, word_counts)

            # 添加新的 token 到词汇表
            new_id = len(self.vocab)
            self.vocab[new_token] = new_id

            # 记录合并规则
            self.merges.append(best_pair)

            if verbose and len(self.vocab) % 1000 == 0:
                print(f"  词汇表大小: {len(self.vocab)}, 最近合并: {best_pair}")

        # 构建反向词汇表
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}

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

        # 将文本按字符分割
        chars = list(text) + ['</w>']
        tokens = [chars[0]] if chars else []

        # 贪心合并：应用所有合并规则
        for merge_pair in self.merges:
            new_tokens = []
            i = 0
            while i < len(tokens):
                # 尝试查找当前位置开始的合并对
                found = False
                if i < len(tokens) - 1:
                    current_pair = (tokens[i], tokens[i + 1])
                    if current_pair == merge_pair:
                        new_tokens.append(''.join(merge_pair))
                        i += 2
                        found = True
                        continue

                if not found:
                    new_tokens.append(tokens[i])
                    i += 1

            tokens = new_tokens

        # 转换为 token IDs，未知 token 使用 <unk>
        token_ids = []
        for token in tokens:
            if token in self.vocab:
                token_ids.append(self.vocab[token])
            elif token == '</w>':
                continue  # 词边界标记不参与训练
            else:
                # 对于未知字符，尝试逐字符编码
                for char in token:
                    if char in self.vocab:
                        token_ids.append(self.vocab[char])
                    else:
                        token_ids.append(self.vocab['<unk>'])

        return token_ids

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

        # 将 token IDs 转换回 tokens
        tokens = [self.reverse_vocab.get(tid, '<unk>') for tid in token_ids]

        # 移除 </w> 标记并拼接
        text = ''.join([t for t in tokens if t != '</w>'])

        return text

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