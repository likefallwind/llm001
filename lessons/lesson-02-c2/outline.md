# 第 2 课：第 2 课 · Transformer 架构总览与自注意力机制

建立对 Transformer 整体架构的系统认知，理解编码器-解码器与纯解码器（GPT）的架构差异，深入掌握 Query-Key-Value 视角下的自注意力数学原理。

## 本节学习目标
- 理解 Transformer 整体架构：编码器-解码器模式与纯解码器（GPT）模式的适用场景
- 掌握自注意力机制中 Query、Key、Value 的数学含义与计算流程
- 理解 Scaled Dot-Product Attention 中缩放因子对梯度稳定性的关键作用

## 涉及知识点
- 2.1 Transformer 演进背景：从 RNN 到注意力机制的范式转变
- 2.2 编码器-解码器架构 vs 纯解码器（GPT）架构的对比分析
- 2.3 Self-Attention 的 Query-Key-Value 计算：数学原理与代码实现
- 2.4 Scaled Dot-Product Attention：缩放因子 √dk 的理论推导与梯度稳定性

## 对应项目任务
- 本节配套一个动手项目，详见 project/ 目录
