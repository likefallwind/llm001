"""
完整数据处理流水线

整合数据清洗、去重、分词和数据加载的端到端流水线。
支持命令行参数，可选择执行不同的处理阶段。
"""

import argparse
import os
import sys
from pathlib import Path
from tqdm import tqdm
from typing import List

# 导入本地模块
from data_cleaner import clean_dataset
from dedup import deduplicate_dataset
from bpe_tokenizer import SimpleBPETokenizer
from dataloader import create_dataloader


def load_raw_texts(path: str) -> List[str]:
    """
    从文件加载原始文本

    支持纯文本文件，每行视为一个独立的文本样本。

    Args:
        path: 文本文件路径

    Returns:
        文本列表
    """
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(line)
    return texts


def save_texts(texts: List[str], path: str):
    """保存文本列表到文件"""
    with open(path, "w", encoding="utf-8") as f:
        for text in texts:
            f.write(text + "\n")


def run_cleaning(input_path: str, output_path: str, strip_newlines: bool = False):
    """
    运行数据清洗阶段

    Args:
        input_path: 原始语料路径
        output_path: 清洗后语料路径
        strip_newlines: 是否去除换行符
    """
    print(f"[阶段1] 数据清洗: {input_path} -> {output_path}")

    # TODO: 加载原始文本
    # TODO: 调用 clean_dataset 进行清洗
    # TODO: 保存清洗后的文本
    # TODO: 打印统计信息
    pass


def run_dedup(input_path: str, output_path: str):
    """
    运行去重阶段

    Args:
        input_path: 清洗后语料路径
        output_path: 去重后语料路径
    """
    print(f"[阶段2] 去重: {input_path} -> {output_path}")

    # TODO: 加载文本
    # TODO: 调用 deduplicate_dataset 进行去重
    # TODO: 保存去重后的文本
    # TODO: 打印统计信息
    pass


def run_tokenizer_train(
    input_path: str,
    vocab_size: int = 8000,
    output_path: str = "tokenizer.json"
):
    """
    训练 BPE 分词器

    Args:
        input_path: 训练语料路径
        vocab_size: 目标词汇表大小
        output_path: 分词器保存路径
    """
    print(f"[阶段3] 训练 BPE 分词器: {input_path}")

    # TODO: 加载语料
    # TODO: 创建并训练分词器
    # TODO: 保存分词器
    pass


def run_dataloader_demo(
    tokenizer_path: str,
    data_path: str,
    batch_size: int = 8
):
    """
    演示 DataLoader 的使用

    Args:
        tokenizer_path: 分词器路径
        data_path: 数据文件路径
        batch_size: 批次大小
    """
    print(f"[阶段4] DataLoader 演示")

    # TODO: 加载分词器
    # TODO: 加载数据并分词
    # TODO: 创建 DataLoader
    # TODO: 遍历并打印前几个 batch 的形状
    pass


def main():
    parser = argparse.ArgumentParser(description="LLM 数据处理流水线")
    parser.add_argument(
        "--stage",
        type=str,
        choices=["clean", "dedup", "tokenizer", "dataloader", "all"],
        default="all",
        help="执行的阶段：clean(清洗), dedup(去重), tokenizer(训练分词器), dataloader(DataLoader演示), all(全部)"
    )
    parser.add_argument("--input", type=str, help="输入文件路径")
    parser.add_argument("--output", type=str, help="输出文件路径")
    parser.add_argument("--vocab-size", type=int, default=8000, help="词汇表大小")
    parser.add_argument("--batch-size", type=int, default=8, help="批次大小")
    parser.add_argument("--tokenizer", type=str, default="tokenizer.json", help="分词器文件路径")

    args = parser.parse_args()

    # 默认路径
    base_dir = Path("data")
    raw_path = args.input or str(base_dir / "raw" / "corpus.txt")
    cleaned_path = args.output or str(base_dir / "cleaned.txt")
    deduped_path = str(base_dir / "deduped.txt")
    tokenizer_path = args.tokenizer

    # 确保目录存在
    base_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "clean" or args.stage == "all":
        run_cleaning(raw_path, cleaned_path)

    if args.stage == "dedup" or args.stage == "all":
        run_dedup(cleaned_path, deduped_path)

    if args.stage == "tokenizer" or args.stage == "all":
        run_tokenizer_train(deduped_path, args.vocab_size, tokenizer_path)

    if args.stage == "dataloader" or args.stage == "all":
        run_dataloader_demo(tokenizer_path, deduped_path, args.batch_size)

    print("\n流水线执行完成！")


if __name__ == "__main__":
    main()