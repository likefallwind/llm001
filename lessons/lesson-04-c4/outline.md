# 第 4 课：第 4 课 · 多头注意力、因果掩码与位置编码实现

系统实现 Transformer 的三个核心机制：Multi-Head Attention 的并行计算、Causal Mask 的下三角设计、以及多种位置编码的实现方式。

## 本节学习目标
- 实现 Multi-Head Attention，理解多头注意力相比单头注意力的表达能力提升
- 掌握因果掩码（Causal Mask）实现，防止语言模型在训练时看到未来 Token
- 理解绝对位置编码（Sinusoidal）与相对位置编码的设计动机与代码实现

## 涉及知识点
- 4.1 Multi-Head Attention：并行计算实现与多头与单头表达能力的对比
- 4.2 因果掩码（Causal Mask）：下三角矩阵实现与序列长度的动态处理
- 4.3 绝对位置编码：Sinusoidal 位置编码的数学直觉与 PyTorch 实现
- 4.4 相对位置编码：RoPE 的旋转矩阵实现与其在长文本建模中的优势

## 对应项目任务
- 本节配套一个动手项目，详见 project/ 目录
