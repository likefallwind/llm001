"""
语料去重模块：对清洗后的语料进行多层次去重

支持精确去重（基于哈希）和基于长度/质量规则的过滤。
"""

import hashlib
from typing import List, Set, Tuple


def compute_hash(text: str, algorithm: str = "md5") -> str:
    """
    计算文本的哈希值

    Args:
        text: 待哈希的文本
        algorithm: 哈希算法，可选 md5, sha256

    Returns:
        十六进制哈希字符串
    """
    if algorithm == "md5":
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    elif algorithm == "sha256":
        return hashlib.sha256(text.encode('utf-8')).hexdigest()
    else:
        raise ValueError(f"不支持的哈希算法: {algorithm}")


def exact_dedup(texts: List[str]) -> Tuple[List[str], dict]:
    """
    精确去重：移除完全相同的内容

    基于哈希集合实现，O(1) 的查找复杂度。

    Args:
        texts: 文本列表

    Returns:
        (去重后的文本列表, 统计信息字典)
    """
    seen: Set[str] = set()
    unique = []
    original_count = len(texts)

    for text in texts:
        h = compute_hash(text)
        if h not in seen:
            seen.add(h)
            unique.append(text)

    duplicates_removed = original_count - len(unique)

    stats = {
        "original_count": original_count,
        "unique_count": len(unique),
        "duplicates_removed": duplicates_removed,
        "dedup_rate": duplicates_removed / original_count if original_count > 0 else 0,
    }

    return unique, stats


def length_filter(texts: List[str], min_len: int = 10, max_len: int = 50000) -> List[str]:
    """
    长度过滤：移除过长或过短的异常文本

    过短的文本可能是不完整的片段或噪声；
    过长的文本可能是日志文件或非文本内容。

    Args:
        texts: 文本列表
        min_len: 最小字符长度
        max_len: 最大字符长度

    Returns:
        长度符合要求的文本列表
    """
    filtered = [text for text in texts if min_len <= len(text) <= max_len]
    return filtered


def deduplicate_dataset(
    texts: List[str],
    min_length: int = 10,
    max_length: int = 50000
) -> Tuple[List[str], dict]:
    """
    综合去重流水线

    执行完整的去重流程：
    1. 精确去重（移除完全相同的内容）
    2. 长度过滤（移除异常长度的文本）

    Args:
        texts: 原始文本列表
        min_length: 最小长度阈值
        max_length: 最大长度阈值

    Returns:
        (去重后的文本列表, 统计信息字典)
    """
    stats = {
        "original_count": len(texts),
        "after_exact_dedup": 0,
        "after_length_filter": 0,
        "exact_duplicates_removed": 0,
        "length_filtered": 0,
    }

    # 步骤1：精确去重
    texts, dedup_stats = exact_dedup(texts)
    stats["after_exact_dedup"] = dedup_stats["unique_count"]
    stats["exact_duplicates_removed"] = dedup_stats["duplicates_removed"]

    # 步骤2：长度过滤
    original_count = len(texts)
    texts = length_filter(texts, min_length, max_length)
    stats["after_length_filter"] = len(texts)
    stats["length_filtered"] = original_count - len(texts)

    return texts, stats


if __name__ == "__main__":
    # 测试用例
    test_texts = [
        "这是一段正常的文本内容",
        "这是一段正常的文本内容",  # 完全重复
        "短",  # 长度过短
        "a" * 100000,  # 长度过长
        "   ",  # 空白文本
        "正常长度的第二段文本",
    ]

    print("去重模块测试")
    print("=" * 50)

    deduped, stats = deduplicate_dataset(test_texts)
    print(f"原始数量: {stats['original_count']}")
    print(f"精确去重后: {stats['after_exact_dedup']}")
    print(f"最终数量: {stats['after_length_filter']}")
    print(f"移除总数: {stats['original_count'] - stats['after_length_filter']}")
    print("-" * 50)
    print("去重后的文本:")
    for i, text in enumerate(deduped):
        print(f"  {i + 1}. {repr(text[:50])}...")