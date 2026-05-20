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
    # 使用正则表达式匹配并移除HTML标签
    # 模式解释：
    # <[^>]+> 匹配 < 开头，[^>]+ 匹配一个或多个非>字符，> 结尾
    # 这可以匹配普通标签如 <p> 和自闭合标签如 <br/>
    clean = re.sub(r'<[^>]+>', '', text)
    return clean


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
    # NFKC: Normalization Form Compatibility Composition
    # 同时做规范化和兼容性分解
    return unicodedata.normalize('NFKC', text)


def normalize_whitespace(text: str) -> str:
    """
    规范化空白字符：合并多余空格、处理换行符

    Args:
        text: 包含多余空白的文本

    Returns:
        空白规范化的文本
    """
    # 将Tab替换为空格
    text = text.replace('\t', ' ')

    # 将多个连续空格合并为单个空格
    text = re.sub(r' +', ' ', text)

    # 将连续超过2个的换行压缩为2个（保留段落分隔）
    text = re.sub(r'\n{3,}', '\n\n', text)

    # 去除每行首尾的空白
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)

    return text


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

    # 按顺序执行清洗步骤
    text = normalize_unicode(text)     # Unicode规范化
    text = remove_html_tags(text)      # 移除HTML标签
    text = normalize_whitespace(text)  # 空白规范化

    # 可选：去除所有换行符
    if strip_newlines:
        text = text.replace('\n', ' ')

    return text


def clean_dataset(texts: List[str], strip_newlines: bool = False) -> List[str]:
    """
    批量清洗文本数据集

    Args:
        texts: 原始文本列表
        strip_newlines: 是否去除所有换行符

    Returns:
        清洗后的文本列表
    """
    # 使用列表推导式批量处理
    return [clean_text(text, strip_newlines) for text in texts if clean_text(text, strip_newlines)]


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