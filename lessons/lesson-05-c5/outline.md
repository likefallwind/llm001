# 第 5 课：第 5 课 · Transformer 核心组件：残差、Norm 与 FFN

深入实现 Transformer 的基础构件：残差连接与跳跃连接的梯度优势、LayerNorm 的归一化机制、以及 FFN 层的升维-非线性-降维设计。

## 本节学习目标
- 理解残差连接在 Transformer 中解决梯度消失问题的机制与代码实现
- 掌握 LayerNorm 的均值方差归一化维度选择及其与 BatchNorm 的核心区别
- 理解 FFN 层中升维-非线性-降维的设计原理，了解 SwiGLU 等激活函数变体

## 涉及知识点
- 5.1 残差连接与跳跃连接：梯度流分析与 Transformer 中的残差布局设计
- 5.2 Layer Normalization：归一化维度、ε 参数作用与 PyTorch 原生实现对比
- 5.3 前馈神经网络（FFN）：升维-非线性-降维的设计与 SwiGLU 变体实现
- 5.4 完整 Encoder/Decoder Block 组装：从模块到可配置 Transformer 的架构实践

## 对应项目任务
- 本节配套一个动手项目，详见 project/ 目录
