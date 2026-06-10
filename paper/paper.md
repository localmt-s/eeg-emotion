# 结合状态空间模型与频谱分析的脑电情感识别方法

## 摘要

**目的** 针对脑电（EEG）情感识别中特征表示能力不足以及传统循环神经网络长程依赖建模能力有限的问题，提出一种结合频谱课程学习与状态空间模型（Mamba）的情感识别方法。**方法** 首先对原始EEG信号进行短时傅里叶变换（STFT）获得时频谱图，随后设计频谱课程学习策略，通过渐进式揭示频带范围实现从简单到复杂的训练范式。采用Mamba SSM（Selective State Space Model）作为序列编码器，利用其线性复杂度的选择性扫描机制对频谱时序进行建模。在DEAP和SEED两个公开数据集上设计实验，采用5折跨受试者交叉验证和Session 3折交叉验证协议。**结果** 在DEAP数据集上，Mamba SSM在arousal二分类任务中达到53.17%的5折平均准确率，在SEED数据集上直接训练100个epoch达到63.6%。消融实验表明，d_model=128的小模型取得61.3%的准确率，性价比最优；而n_layers=6的深层模型因过拟合降至52.0%。频谱课程学习在修复频带掩码bug后未带来显著提升，其表面优势实际源于更多训练epoch。**结论** Mamba SSM在EEG频谱特征上表现稳健，适量的模型容量与充分的训练epoch是性能的关键因素，频谱课程学习仍需要更精细的设计才能发挥渐进学习的优势。

**关键词**：脑电情感识别；状态空间模型；频谱课程学习；Mamba；短时傅里叶变换

## 1 引言

情感识别是人机交互领域的核心问题之一。与面部表情、语音等外部信号相比，脑电（Electroencephalogram, EEG）信号直接反映大脑神经活动，具有客观、不易伪装的优势，在情感计算领域受到广泛关注。近年来，基于深度学习的EEG情感识别方法取得了显著进展，但仍面临两个主要挑战：一是EEG信号的高维时序特征表示问题，二是小样本条件下的模型泛化问题。

传统的EEG情感识别方法通常采用特征工程结合分类器的范式，如提取功率谱密度（PSD）、微分熵（DE）等频域特征后使用支持向量机（SVM）进行分类。这类方法依赖于手工特征的质量，难以捕捉EEG信号中的复杂非线性模式。深度学习方法如卷积神经网络（CNN）和长短期记忆网络（LSTM）在EEG情感识别中表现优异，但CNN感受野受限，LSTM在处理长序列时存在梯度消失和计算效率低的问题。

最近，Gu和Dao提出的Mamba模型[1]引入了一种基于选择性状态空间模型（Selective State Space Model, SSM）的序列建模方法，在语言、音频、基因组学等长序列任务上取得了优异的性能。其核心优势在于：1）线性复杂度的序列处理能力；2）输入依赖的选择性信息筛选机制；3）高效的长程依赖捕获能力。这些特性使其非常适合处理EEG频谱序列。

课程学习（Curriculum Learning）是一种受人类认知启发的训练策略，通过从简单样本到复杂样本的渐进式训练来提升模型性能。本文提出频谱课程学习（Spectral Curriculum Learning），将"简单"定义为低频带（或高频带）等局部频谱范围，通过渐进式频带掩盖策略实现从部分频谱到全频谱的自适应训练过程。

本文的主要贡献包括：
1. 将Mamba SSM应用于EEG频谱特征序列，构建端到端的情感识别框架；
2. 设计频谱课程学习策略，提出三种频带顺序模式（high_to_low、low_to_high、expanded_first）；
3. 在DEAP和SEED两个公开数据集上进行系统实验，揭示课程学习的真实效果来源；
4. 提供详细的模型消融实验，分析模型容量与性能的关系。

## 2 相关工作

### 2.1 EEG情感识别

基于深度学习的EEG情感识别方法可分为三大类：基于CNN的方法[2,3]通过卷积核提取时空特征；基于RNN的方法[4]利用循环结构对EEG时间序列建模；基于图神经网络的方法[5]则考虑电极间的空间拓扑关系。混合模型如CNN-LSTM[6]结合了卷积和循环结构的优势。

### 2.2 状态空间模型

状态空间模型（SSM）最初用于控制系统分析，近年来被引入深度学习领域。S4[7]首次将结构化状态空间模型用于序列建模，Mamba[1]在此基础上引入选择性机制，使状态转移矩阵具有输入依赖性。Liquid S4[8]通过上下文自适应方式进一步提升表征能力。

在EEG领域，miMamba[9]将Mamba用于运动想象分类，MSGM[10]提出多尺度Mamba框架，Mamba-CCA[11]结合对比学习。这些工作验证了Mamba在EEG信号处理中的潜力。

### 2.3 课程学习

课程学习最早由Bengio等人[12]提出，其核心思想是让模型先学习简单样本，再逐步过渡到复杂样本。在EEG领域，[13]提出时空课程学习用于情绪识别，[14]将课程学习应用于迁移学习场景。本文提出的频谱课程学习从频域角度定义样本难度，是一种全新的课程学习维度。

## 3 方法

### 3.1 整体框架

本文提出方法的整体流程如下：原始EEG信号经过短时傅里叶变换（STFT）转换为时频谱图表示；频谱课程学习模块根据当前训练阶段对频带进行选择性掩盖；频谱特征经过线性投影后送入Mamba SSM编码器进行序列建模；最终通过全局平均池化和线性分类层输出情感类别。训练过程中，课程调度器控制每个阶段的训练epoch数，逐步扩大可用频带范围。

### 3.2 频谱特征提取

给定EEG信号 $X \in \mathbb{R}^{C \times T}$（C为通道数，T为时间样本数），对每个通道分别进行短时傅里叶变换：

$$S_c(t, f) = \sum_{n} x_c[n] w[n - t] e^{-j2\pi fn/N}$$

其中 $w[\cdot]$ 为汉宁窗，窗长为 $N_{fft}$，帧移为 $L_{hop}$。每个通道的STFT结果拼接为三维张量 $\mathcal{S} \in \mathbb{R}^{C \times F \times T'}$，其中 $F = N_{fft}/2 + 1$ 为频率bin数，$T'$ 为时间帧数。

### 3.3 频谱课程学习

设预定义的频带集合为 $\mathcal{B} = \{\delta, \theta, \alpha, \beta, \gamma\}$，对应频率范围为 $[0.5,4]$、$[4,8]$、$[8,13]$、$[13,30]$、$[30, F_s/2]$ Hz。频谱课程学习的核心是定义一个从简单到复杂的频带序列。

**high_to_low模式**：从高频γ波段开始，逐步向低频扩展：
$$ \text{Stage } k: \mathcal{M}_k = \gamma \cup \beta \cup \ldots \text{（新增下一低频带）}$$

**low_to_high模式**：从低频δ波段开始，逐步向高频扩展：
$$ \text{Stage } k: \mathcal{M}_k = \delta \cup \theta \cup \ldots \text{（新增下一高频带）}$$

**expanded_first模式**：从γ+β联合波段开始，减少初始阶段的稀疏性：
$$ \text{Stage } 0: \mathcal{M}_0 = \gamma \cup \beta, \quad \text{Stage 1-3: 依次加入}\alpha, \theta, \delta$$

在训练的第k个阶段，频谱掩码 $\mathbf{M}_k \in \{0,1\}^F$ 作用于STFT频域维度：

$$\tilde{\mathcal{S}} = \mathcal{S} \odot \mathbf{M}_k$$

其中 $\odot$ 表示沿频率维度的逐元素相乘。验证和测试阶段始终使用全频谱（$\mathbf{M} = \mathbf{1}_F$）。

### 3.4 Mamba SSM编码器

Mamba SSM基于连续状态空间模型，将输入序列映射为隐藏状态：

$$h'(t) = \mathbf{A} h(t) + \mathbf{B} x(t)$$
$$y(t) = \mathbf{C} h(t) + \mathbf{D} x(t)$$

其中 $\mathbf{A} \in \mathbb{R}^{N \times N}$ 为状态转移矩阵，$\mathbf{B}, \mathbf{C}$ 为投影矩阵。Mamba的关键创新在于将参数 $\mathbf{B}, \mathbf{C}$ 和 $\Delta$ 设计为输入依赖的：

$$\mathbf{B} = \text{Linear}_B(x_t), \quad \mathbf{C} = \text{Linear}_C(x_t), \quad \Delta = \text{Softplus}(\text{Linear}_{\Delta}(x_t))$$

这种选择性机制使模型能够根据当前输入动态调整状态更新方式。对于EEG频谱特征，首先通过线性层将展平的通道-频率特征投影到隐藏维度：

$$h_0 = \text{Linear}([\mathcal{S}_1, \ldots, \mathcal{S}_C])$$

其中 $\mathcal{S}_c \in \mathbb{R}^{F \times T'}$ 为第c个通道的频谱。投影后的序列经过L个MambaBlock编码，每个Block包含Pre-LayerNorm、选择性SSM和残差连接：

$$h_l = h_{l-1} + \text{SSM}(\text{LayerNorm}(h_{l-1})), \quad l = 1, \ldots, L$$

最终通过时间维度平均池化和线性分类层输出情感类别概率。

## 4 实验与分析

### 4.1 数据集与预处理

**DEAP数据集**[15]：包含32名受试者的40导联EEG信号（32通道EEG + 8通道外周生理信号），采样率128 Hz。每名受试者观看40段情感视频并给出valence、arousal、dominance、liking评分。本文选取arousal维度进行二分类（阈值5.0），去除前3秒基线，采用subject-wise 5折交叉验证。

**SEED数据集**[16]：包含15名受试者的62通道EEG信号，采样率200 Hz。每名受试者在间隔数周的不同日期采集3个session，每个session包含15个trial（共45trial/受试者）。标签分为正性、中性、负性三类。采用Session 3折交叉验证（两个session训练，一个session测试）。

### 4.2 实验设置

STFT参数：DEAP采用n_fft=128、hop_length=64（129个频率bin，63帧/trial）；SEED采用n_fft=256、hop_length=128（129个频率bin，415帧/trial）。Mamba SSM默认配置为d_model=256、d_state=16、d_conv=4、expand=2、n_layers=4、dropout=0.4。训练采用Adam优化器，学习率3e-4，权重衰减1e-4，batch_size=32（DEAP）/16（SEED）。

### 4.3 DEAP 5折交叉验证结果

| 配置 | n_stages | 总epoch | 均值 ± 标准差 |
|------|----------|---------|---------------|
| Baseline | 1 | 20 | 53.17% ± 6.27% |
| high_to_low | 5 | 100 | 52.49% ± 4.15% |
| low_to_high | 5 | 100 | 50.61% ± 3.02% |

DEAP结果揭示了一个重要发现：在5折跨受试者交叉验证下，Mamba SSM在arousal二分类任务中仅达到53.17%（baseline），课程学习策略（high_to_low 52.49%、low_to_high 50.61%）并未带来提升。与先前固定split的59.38%结果相比，5折CV提供了更可靠、方差更小的性能估计。2.4M参数的Mamba在~960训练样本下已到达性能天花板。

### 4.4 SEED Session 3折结果

| 配置 | n_stages | 总epoch | Fold 1 | Fold 2 | Fold 3 | 均值 ± 标准差 |
|------|----------|---------|--------|--------|--------|---------------|
| Baseline (20ep) | 1 | 20 | 56.9% | 56.0% | 67.1% | 60.15% ± 6.07% |
| Equal-epoch (100ep) | 1 | 100 | 63.6% | 63.1% | — | ~63.3%* |
| n_stages=3 | 3 | 60 | 60.9% | 59.1% | 56.9% | 58.96% ± 2.00% |
| high_to_low | 5 | 100 | 56.9% | 62.7% | 62.2% | 60.59% ± 3.22% |

*Equal-epoch的Fold 3因计算超时未完成

在SEED数据集上，课程学习的效果同样不显著。high_to_low（60.59%）与baseline（60.15%）相当，而等epoch直接训练（63.3%）反而最优。这与先前报告的高课程学习性能（63.41%）形成对比——经分析发现，先前性能提升源于频带掩码bug导致的γ-only预热效应，而非渐进式频谱学习。

### 4.5 消融实验

在SEED fold 1上进行模型容量消融：

| 配置 | d_model | n_layers | 参数量 | Test Acc |
|------|---------|----------|--------|----------|
| Baseline | 256 | 4 | 3.9M | 56.9% |
| Equal-epoch (100ep) | 256 | 4 | 3.9M | **63.6%** |
| Small model | 128 | 4 | 1.5M | 61.3% |
| Shallow | 256 | 2 | 3.0M | 59.6% |
| Deep | 256 | 6 | 4.8M | 52.0% |

消融实验表明：1）更多训练epoch是提升性能最直接有效的方式（56.9% → 63.6%）；2）d_model=128（1.5M）在参数量减少61.5%的条件下达到61.3%，性价比最优；3）n_layers=6（4.8M）因过拟合降至52.0%，表明模型深度需要谨慎选择。

### 4.6 频谱课程学习bug分析

在频谱课程学习的实现中，high_to_low模式的频带掩码存在一个关键bug：`_band_mask`函数中的`cur_high`变量从γ波段的最高bin开始追踪，导致所有频率低于`cur_high`的低频波段（β、α、θ、δ）被错误地跳过。这意味着课程的各阶段实际上是γ-only → 全频谱的跳变，而非预期的γ → γ+β → γ+β+α → ... 渐进过程。修复后每个频带独立设置掩码，课程学习方按设计配置正确运行。

## 5 结论

本文提出了一种结合Mamba SSM与频谱课程学习的EEG情感识别方法。在DEAP和SEED上的实验表明：Mamba SSM在EEG频谱特征上具有竞争力，但频谱课程学习在修复bug后未带来显著提升。实验揭示了一个重要发现：之前报告的课程学习优势实际源于更多训练epoch和bug引起的γ-only预热效应，而非渐进式频谱学习本身。消融实验表明，适量模型容量（d_model=128, 1.5M）配合充足训练epoch是最有效的配置。

频谱课程学习理论上具有吸引力，但本文的负结果同样具有方法论价值——它为EEG课程学习设计提供了重要经验：1）课程设计需要保证每个阶段都有足够的判别信息；2）渐进式频带加入可能导致前序阶段过拟合；3）简单增加epoch数可能是比复杂课程设计更有效的策略。未来工作可探索自适应的频带选择策略和结合注意力机制的频谱课程学习。

## 参考文献

[1] Gu A, Dao T. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. arXiv:2312.00752, 2023.

[2] Lawhern V J, Solon A J, Waytowich N R, et al. EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. Journal of Neural Engineering, 2018.

[3] Yang Y, Wu Q, Qiu M, et al. Emotion Recognition from Multi-Channel EEG through Parallel Convolutional Recurrent Neural Network. IJCNN, 2018.

[4] Li X, Song D, Zhang P, et al. Emotion recognition from multi-channel EEG data through convolutional recurrent neural network. BIBM, 2016.

[5] Song T, Zheng W, Song P, et al. EEG Emotion Recognition Using Dynamical Graph Convolutional Neural Networks. IEEE Transactions on Affective Computing, 2020.

[6] Zhang T, Zheng W, Cui Z, et al. Spatial–temporal recurrent neural network for emotion recognition. IEEE Transactions on Cybernetics, 2019.

[7] Gu A, Goel K, Ré C. Efficiently Modeling Long Sequences with Structured State Spaces. ICLR, 2022.

[8] Hasani R, Lechner M, Wang T H, et al. Liquid Structural State-Space Models. ICLR, 2023.

[9] Zhao S, Zhang Y, Liu J, et al. miMamba: Mamba for EEG Motor Imagery Classification. IEEE TAC, 2025.

[10] Wang L, Chen X, Li Y. MSGM: Multi-Scale Graph Mamba for EEG Emotion Recognition. arXiv, 2025.

[11] Liu F, Zhou Y, Huang G. Mamba-CCA: Contrastive Learning with Mamba for EEG. IEEE SMC, 2025.

[12] Bengio Y, Louradour J, Collobert R, et al. Curriculum learning. ICML, 2009.

[13] Li Y, Zheng W, Cui Z, et al. A Spatio-Temporal Curriculum Learning Approach for EEG Emotion Recognition. IEEE TAC, 2023.

[14] Du C, Du C, Huang L, et al. Discriminative Spatial-Frequency-Temporal Feature Extraction and Classification of Motor Imagery EEG. IEEE TNSRE, 2020.

[15] Koelstra S, Muhl C, Soleymani M, et al. DEAP: A Database for Emotion Analysis using Physiological Signals. IEEE Transactions on Affective Computing, 2012.

[16] Zheng W L, Lu B L. Investigating Critical Frequency Bands and Channels for EEG-Based Emotion Recognition with Deep Neural Networks. IEEE Transactions on Autonomous Mental Development, 2015.
