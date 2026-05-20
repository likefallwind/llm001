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
        return {
            'input_ids': torch.tensor(self.data[idx], dtype=torch.long)
        }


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
    # 提取所有 input_ids
    input_ids_list = [item['input_ids'] for item in batch]

    # 计算当前 batch 中的最大长度（不超过 max_length）
    batch_max_len = min(max(len(ids) for ids in input_ids_list), max_length)

    # padding 并创建 attention_mask
    padded_input_ids = []
    attention_masks = []

    for ids in input_ids_list:
        # 截断超长序列
        ids = ids[:max_length]

        # 计算需要 padding 的长度
        padding_len = batch_max_len - len(ids)

        # 添加 padding
        padded_ids = torch.cat([
            ids,
            torch.tensor([pad_token_id] * padding_len, dtype=torch.long)
        ])
        padded_input_ids.append(padded_ids)

        # 创建 attention_mask：有效位置为1，padding位置为0
        mask = torch.cat([
            torch.ones(len(ids), dtype=torch.long),
            torch.zeros(padding_len, dtype=torch.long)
        ])
        attention_masks.append(mask)

    # 堆叠为批次张量
    input_ids = torch.stack(padded_input_ids)
    attention_mask = torch.stack(attention_masks)

    # 对于因果语言模型，labels 等于 input_ids
    # padding 位置的 labels 设置为 -100，在计算 loss 时会被忽略
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
    }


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
    # 创建 Dataset
    dataset = TokenizedDataset(token_ids_list)

    # 创建 DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda batch: collate_fn(batch, pad_token_id, max_length),
        pin_memory=True,  # 加速 GPU 传输
        drop_last=False,  # 保留最后一个不完整的 batch
    )

    return dataloader


if __name__ == "__main__":
    # 使用模拟数据进行测试
    print("DataLoader 测试")
    print("=" * 50)

    # 模拟分词后的数据（不同长度的序列）
    random.seed(42)
    mock_token_ids = [
        [random.randint(1, 1000) for _ in range(random.randint(10, 50))]
        for _ in range(100)
    ]

    print(f"生成 {len(mock_token_ids)} 条模拟数据")

    # 创建 DataLoader
    dataloader = create_dataloader(
        mock_token_ids,
        batch_size=8,
        max_length=64,
        shuffle=True,
        num_workers=0,  # 测试时使用0避免多进程问题
    )

    # 遍历几个 batch 进行测试
    print("\n遍历 DataLoader:")
    for i, batch in enumerate(dataloader):
        if i >= 3:  # 只显示前3个batch
            break
        print(f"  Batch {i + 1}:")
        print(f"    input_ids shape: {batch['input_ids'].shape}")
        print(f"    attention_mask shape: {batch['attention_mask'].shape}")
        print(f"    labels shape: {batch['labels'].shape}")

    print("\nDataLoader 测试完成！")