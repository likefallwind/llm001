# 从零到一构建大语言模型：代码驱动的LLM实战课

## 课程信息
- 目标受众：有一定基础的入门开发者
- 难度：入门 → 进阶
- 总课时：约 12 小时（12 课时，每课时约 60 分钟）
- 风格：实战驱动 · 代码优先

## 课程目录
### 第 1 课：第 1 课 · 语言模型基础：从概率定义到自回归建模
系统讲解语言模型的概率定义、评估指标（困惑度），从 N-gram 到神经语言模型的演进，理解自回归条件概率分解与训练范式。
- 学习目标：理解语言模型的概率定义，能够用条件概率链式法则描述文本生成过程；掌握困惑度（Perplexity）作为核心评估指标的计算方法及其含义；理解从 N-gram 到神经网络语言模型的技术演进与分布式表示的核心思想
- 小节：1.1 语言模型概率定义：链式法则与联合概率分解；1.2 评估指标：困惑度（Perplexity）的数学推导与实践解读；1.3 N-gram 模型回顾：平滑技术与长距离依赖的局限；1.4 神经语言模型：分布式词表示与端到端学习的革命性意义

### 第 2 课：第 2 课 · Transformer 架构总览与自注意力机制
建立对 Transformer 整体架构的系统认知，理解编码器-解码器与纯解码器（GPT）的架构差异，深入掌握 Query-Key-Value 视角下的自注意力数学原理。
- 学习目标：理解 Transformer 整体架构：编码器-解码器模式与纯解码器（GPT）模式的适用场景；掌握自注意力机制中 Query、Key、Value 的数学含义与计算流程；理解 Scaled Dot-Product Attention 中缩放因子对梯度稳定性的关键作用
- 小节：2.1 Transformer 演进背景：从 RNN 到注意力机制的范式转变；2.2 编码器-解码器架构 vs 纯解码器（GPT）架构的对比分析；2.3 Self-Attention 的 Query-Key-Value 计算：数学原理与代码实现；2.4 Scaled Dot-Product Attention：缩放因子 √dk 的理论推导与梯度稳定性

### 第 3 课：第 3 课 · 数据工程：语料清洗、Tokenizer 与数据加载
掌握高质量训练数据的全链路处理流程：从原始语料清洗到 BPE 分词器的原理与训练，再到 PyTorch DataLoader 的高效数据加载实现。
- 学习目标：掌握文本语料的去重、格式标准化、噪声过滤等数据质量控制技术；深入理解 BPE（Byte Pair Encoding）算法的训练过程与编码解码实现；能够使用 PyTorch DataLoader 实现大规模数据的批处理与高效预处理流水线
- 小节：3.1 原始语料清洗：去重策略、格式标准化与噪声过滤的工程实践；3.2 分词器原理：词级别 vs 子词级别的权衡与词汇表设计影响；3.3 BPE 算法详解：从词频统计到合并规则迭代训练的全过程；3.4 PyTorch DataLoader 实战：自定义 Dataset、collator 与多进程预取优化

### 第 4 课：第 4 课 · 多头注意力、因果掩码与位置编码实现
系统实现 Transformer 的三个核心机制：Multi-Head Attention 的并行计算、Causal Mask 的下三角设计、以及多种位置编码的实现方式。
- 学习目标：实现 Multi-Head Attention，理解多头注意力相比单头注意力的表达能力提升；掌握因果掩码（Causal Mask）实现，防止语言模型在训练时看到未来 Token；理解绝对位置编码（Sinusoidal）与相对位置编码的设计动机与代码实现
- 小节：4.1 Multi-Head Attention：并行计算实现与多头与单头表达能力的对比；4.2 因果掩码（Causal Mask）：下三角矩阵实现与序列长度的动态处理；4.3 绝对位置编码：Sinusoidal 位置编码的数学直觉与 PyTorch 实现；4.4 相对位置编码：RoPE 的旋转矩阵实现与其在长文本建模中的优势

### 第 5 课：第 5 课 · Transformer 核心组件：残差、Norm 与 FFN
深入实现 Transformer 的基础构件：残差连接与跳跃连接的梯度优势、LayerNorm 的归一化机制、以及 FFN 层的升维-非线性-降维设计。
- 学习目标：理解残差连接在 Transformer 中解决梯度消失问题的机制与代码实现；掌握 LayerNorm 的均值方差归一化维度选择及其与 BatchNorm 的核心区别；理解 FFN 层中升维-非线性-降维的设计原理，了解 SwiGLU 等激活函数变体
- 小节：5.1 残差连接与跳跃连接：梯度流分析与 Transformer 中的残差布局设计；5.2 Layer Normalization：归一化维度、ε 参数作用与 PyTorch 原生实现对比；5.3 前馈神经网络（FFN）：升维-非线性-降维的设计与 SwiGLU 变体实现；5.4 完整 Encoder/Decoder Block 组装：从模块到可配置 Transformer 的架构实践

### 第 6 课：第 6 课 · 语言模型架构：Embedding、LM Head 与因果损失
从顶层设计完整的语言模型架构：词嵌入层的前向实现、LM Head 输出层的权重共享、以及因果语言建模的交叉熵损失函数实现。
- 学习目标：实现从词 ID 到密集向量的词嵌入层（Embedding Layer），理解输入输出权重共享机制；掌握语言模型头（LM Head）如何将隐状态映射到词汇表概率分布；实现因果语言建模的 next token prediction 交叉熵损失，正确忽略 padding 位置
- 小节：6.1 词嵌入层（Embedding Layer）：随机初始化与 PyTorch nn.Embedding 实现；6.2 输入输出权重共享（tie_weights）：Embedding 与 LM Head 的权重绑定策略；6.3 因果语言建模损失：next token prediction 目标与 padding 位置忽略实现；6.4 完整 GPT 风格模型组装：嵌入层 + 多层 Transformer Block + LM Head

### 第 7 课：第 7 课 · 模型架构进阶：KV-Cache、GQA 与参数初始化
提升模型推理效率与训练稳定性的关键技术：KV-Cache 在自回归推理中的加速原理、分组查询注意力 GQA 的计算优化、以及 GPT 风格的参数初始化策略。
- 学习目标：理解 KV-Cache 机制在自回归推理时避免重复计算已解码部分的核心原理；掌握 Grouped Query Attention（GQA）通过减少 Key-Value 头数降低推理计算量；理解 GPT 风格的参数初始化方法：残差分支权重缩放、偏置置零等训练稳定性设计
- 小节：7.1 KV-Cache 机制：自回归推理中缓存 Key-Value 对的原理与内存管理策略；7.2 Multi-Query Attention 与 Grouped Query Attention：头数分组设计对比；7.3 模型参数初始化策略：残差分支权重缩放、偏置置零与输出层缩放；7.4 从零构建完整 GPT 模型：配置参数、权重初始化与前向传播验证

### 第 8 课：第 8 课 · 预训练核心（上）：优化器、梯度与学习率调度
掌握模型预训练的基础核心技术：AdamW 优化器的权重衰减分离机制、梯度裁剪与梯度累积的实现、以及 Warmup-Cosine 学习率调度器的设计原理。
- 学习目标：理解 AdamW 优化器的权重衰减分离特性与 epsilon 参数配置对训练稳定性的影响；实现梯度裁剪（Gradient Clipping）防止梯度爆炸的阈值设置与代码实现；实现梯度累积（Gradient Accumulation）通过小批量模拟大批量训练的技术
- 小节：8.1 AdamW 优化器：权重衰减分离原理、epsilon 配置与 PyTorch 实现；8.2 梯度裁剪（Gradient Clipping）：阈值选择与异常梯度检测；8.3 梯度累积（Gradient Accumulation）：累积步数与有效批大小的计算；8.4 Warmup-Cosine 学习率调度器：预热阶段设计原理与 PyTorch 实现

### 第 9 课：第 9 课 · 预训练核心（下）：混合精度、分布式与数据配比
进阶预训练技术：使用 FP16/BF16 混合精度加速训练并节省显存、实现多 GPU 数据并行训练、以及多源数据的混合配比与采样策略设计。
- 学习目标：掌握混合精度训练（Mixed Precision）的 FP16/BF16 与 FP32 混合策略及显存优化；理解多 GPU 数据并行（Data Parallelism）的数据分片与梯度同步机制；掌握预训练数据配比设计与课程学习（Curriculum Learning）采样策略
- 小节：9.1 混合精度训练（Mixed Precision）：BF16 vs FP32、GradScaler 与 loss scaling；9.2 数据并行（Data Parallelism）：多 GPU 梯度同步原理与 PyTorch DDP 实战；9.3 预训练数据配比与采样：多源数据混合比例设计与去重质量控制；9.4 训练监控与 Loss 分析：可视化监控、Loss 曲线解读与异常诊断

### 第 10 课：第 10 课 · 推理解码策略：从贪心到多样化采样
系统掌握自回归语言模型的推理解码技术：贪心解码的实现与局限、多样化采样策略（Temperature/Top-k/Top-p）的参数调控、以及 Beam Search 的宽度优先搜索优化。
- 学习目标：实现贪心解码（Greedy Search）并理解其在生成多样性上的局限性；掌握 Temperature、Top-k、Top-p 等采样策略的原理与参数调试对生成质量的影响；理解 Beam Search 的宽度优先搜索策略及其在搜索空间与生成质量间的权衡
- 小节：10.1 贪心解码（Greedy Search）：概率归一化、重复生成问题与终止条件判断；10.2 多样化采样策略：Temperature 温度控制、Top-k 截断、Top-p 核采样的原理；10.3 Beam Search：宽度扩展、beam 维护与长度惩罚的实现；10.4 KV-Cache 在推理中的集成：生成循环优化与 memory 效率权衡

### 第 11 课：第 11 课 · 推理优化与部署：量化、批处理与推理引擎
面向生产环境的推理优化技术：INT8/INT4 模型量化原理与精度损失评估、变长序列的批量推理优化、以及 FlashAttention 等推理加速技术的集成。
- 学习目标：理解模型量化（Quantization）的 INT8/INT4 原理与精度损失评估方法；掌握变长序列的批量推理策略：动态 padding 与连续批处理（Continuous Batching）；理解 FlashAttention 在推理中提升 attention 计算效率的原理与集成方式
- 小节：11.1 模型量化（Quantization）：对称量化与非对称量化、GPTQ/AWQ 方案对比；11.2 批量推理与动态序列长度：packing 策略、attention mask 优化与 padding 处理；11.3 FlashAttention 集成：分块计算（Fused Kernel）与显存占用优化；11.4 推理引擎构建：从模型到可部署系统的工程化路径与性能基准测试

### 第 12 课：第 12 课 · 微调与能力增强：LoRA、RLHF 与模型蒸馏
大语言模型能力定制与增强的进阶技术：LoRA 低秩适配的参数高效微调、RLHF 人类反馈强化学习的对齐机制、以及知识蒸馏将大模型能力迁移到小模型的技术路径。
- 学习目标：理解 LoRA 低秩适配技术实现大模型低成本微调的原理与参数配置策略；掌握 RLHF 中 Reward Model 训练与 PPO 策略优化的关键步骤与挑战；理解模型蒸馏与压缩将大模型能力迁移到小模型的技术流程与效果评估
- 小节：12.1 LoRA 与参数高效微调：低秩分解原理、秩（rank）选择与目标模块配置；12.2 RLHF 与人类反馈强化学习：Reward Model 构建与 PPO 训练流程；12.3 模型蒸馏与压缩：知识蒸馏训练目标、温度设计与学生模型结构选择；12.4 综合项目实战：从预训练到微调的完整流程回顾与前沿方向展望
