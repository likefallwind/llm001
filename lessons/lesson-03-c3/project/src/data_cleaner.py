"""
文本清洗模块：处理原始语料中的常见噪声问题

本模块负责将异构的原始文本转换为统一格式的清洁文本。
处理范围包括：HTML标签清理、Unicode规范化、空白字符处理等。
"""

import re
import unicodedata
from typing import List, Optional


def remove_html_tags(text: str) -> str:
    """
    移除文本中的HTML标签

    Args:
        text: 包含HTML标签的原始文本

    Returns:
        移除标签后的纯文本
    """
    # TODO: 使用正则表达式移除HTML标签
    # 提示：常见的HTML标签包括 <p>, </p>, <br>, <div>, <span> 等
    # 注意：需要处理自闭合标签和普通标签两种情况
    pass


def normalize_unicode(text: str) -> str:
    """
    Unicode规范化：统一全角/半角字符、分解组合字符

    使用NFKC规范化，将兼容字符转换为等价的标准形式。
    例如：全角字母转换为半角、é 拆分为 e + 组合音符

    Args:
        text: 原始文本

    Returns:
        规范化后的文本
    """
    # TODO: 使用 unicodedata.normalize 进行 NFKC 规范化
    # unicodedata.normalize 的第一个参数可以是 'NFC', 'NFD', 'NFKC', 'NFKD'
    # 我们选择 NFKC 因为它同时做规范化和兼容性分解
    pass


def normalize_whitespace(text: str) -> str:
    """
    规范化空白字符：合并多余空格、处理换行符

    Args:
        text: 包含多余空白的文本

    Returns:
        空白规范化的文本
    """
    # TODO: 实现以下规则：
    # 1. 将连续的多个空格合并为单个空格
    # 2. 将 Tab 替换为空格
    # 3. 保留段落间的单换行（将连续换行压缩为单换行）
    # 4. 去除行首行尾的空白
    pass


def clean_text(text: str, strip_newlines: bool = False) -> str:
    """
    综合文本清洗函数

    这是对外的主入口，按顺序执行所有清洗步骤。

    Args:
        text: 原始文本
        strip_newlines: 是否去除所有换行符（用于短文本处理）

    Returns:
        清洗后的文本
    """
    if not text or not text.strip():
        return ""

    # TODO: 按照以下顺序执行清洗步骤：
    # 1. normalize_unicode - Unicode规范化
    # 2. remove_html_tags - 移除HTML标签
    # 3. normalize_whitespace - 空白规范化
    # 4. 如果 strip_newlines 为 True，则将所有换行替换为空格
    pass


def clean_dataset(texts: List[str], strip_newlines: bool = False) -> List[str]:
    """
    批量清洗文本数据集

    Args:
        texts: 原始文本列表
        strip_newlines: 是否去除所有换行符

    Returns:
        清洗后的文本列表
    """
    # TODO: 使用列表推导式对每条文本调用 clean_text
    # 返回清洗后的文本列表
    pass


if __name__ == "__main__":
    # 测试用例
    test_cases = [
        # HTML标签清理
        "<p>这是一段<strong>重要</strong>文本</p>",
        # Unicode规范化
        "ｆｕｌｌ－ｗｉｄｔｈ　ｔｅｘｔ",
        # 空白处理
        "多   个    空格    和\n\n\n连续换行",
        # 空文本
        "",
        # 纯空白
        "   \n\t  ",
    ]

    print("文本清洗模块测试")
    print("=" * 50)
    for i, test in enumerate(test_cases):
        result = clean_text(test)
        print(f"测试 {i + 1}:")
        print(f"  输入: {repr(test)}")
        print(f"  输出: {repr(result)}")
        print("-" * 50)