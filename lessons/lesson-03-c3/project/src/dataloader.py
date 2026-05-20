"""
PyTorch DataLoader 数据加载模块

本模块演示如何使用 PyTorch 的 Dataset 和 DataLoader
高效地加载和批处理分词后的训练数据。
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Any
import random


class TokenizedDataset(Dataset):
    """
    分词后文本的数据集封装

    将 token 序列存储在内存中，支持随机访问。
    """

    def __init__(self, token_ids_list: List[List[int]]):
        """
        初始化数据集

        Args:
            token_ids_list: token ID 序列的列表
        """
        self.data = token_ids_list

    def __len__(self) -> int:
        """返回数据集中的样本数量"""
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取单个样本

        Args:
            idx: 样本索引

        Returns:
            包含 'input_ids' 的字典
        """
        # TODO: 返回指定索引的 token IDs 作为 PyTorch 张量
        pass


def collate_fn(
    batch: List[Dict[str, torch.Tensor]],
    pad_token_id: int = 0,
    max_length: int = 512
) -> Dict[str, torch.Tensor]:
    """
    批处理整理函数（collate function）

    处理变长序列的 padding，将 batch 中的序列 padding 到相同长度。

    Args:
        batch: 来自 Dataset 的样本列表
        pad_token_id: 用于填充的 token ID
        max_length: 序列的最大长度限制

    Returns:
        整理后的批次字典，包含 'input_ids', 'attention_mask', 'labels'
    """
    # TODO: 实现以下功能：
    # 1. 从 batch 中提取所有 input_ids
    # 2. 找出当前 batch 中的最大长度（不超过 max_length）
    # 3. 对较短的序列进行 padding
    # 4. 生成 attention_mask（全1表示有效token，0表示padding）
    # 5. 对于有监督学习，labels 通常等于 input_ids（CLM任务）
    pass


def create_dataloader(
    token_ids_list: List[List[int]],
    batch_size: int = 8,
    max_length: int = 512,
    shuffle: bool = True,
    num_workers: int = 2,
    pad_token_id: int = 0,
) -> DataLoader:
    """
    创建 DataLoader 的便捷函数

    Args:
        token_ids_list: token ID 序列列表
        batch_size: 每批样本数
        max_length: 序列最大长度
        shuffle: 是否在每个 epoch 前打乱数据
        num_workers: 数据加载的子进程数
        pad_token_id: padding token 的 ID

    Returns:
        配置好的 DataLoader 对象
    """
    # TODO: 创建 Dataset 和 DataLoader
    # 1. 实例化 TokenizedDataset
    # 2. 使用 lambda 或 partial 指定 collate_fn
    # 3. 返回 DataLoader
    pass


if __name__ == "__main__":
    # 使用模拟数据进行测试
    print("DataLoader 测试")
    print("=" * 50)

    # 模拟分词后的数据（不同长度的序列）
    mock_token_ids = [
        [random.randint(1, 1000) for _ in range(random.randint(10, 50))]
        for _ in range(100)
    ]

    print(f"生成 {len(mock_token_ids)} 条模拟数据")

    # 创建 DataLoader
    # TODO: 调用 create_dataloader 函数
    pass

    # 遍历几个 batch 进行测试
    print("\n遍历 DataLoader:")
    # TODO: 使用 enumerate 遍历 dataloader，取前3个 batch
    pass

    print("\nDataLoader 测试完成！")