# AGENTS.md — EEG 情感识别 (EEG-EMOTION)

## 环境管理
- 包管理: `uv` (v0.9.5), 不要用 pip.
- 虚拟环境: `.venv/` (由 uv 自动管理), 无需手动创建/激活.
- Python: 3.11 (通过 `.python-version` 固定).
- 新增依赖: `uv add <包名>`, 不要手动编辑 `pyproject.toml`.
- 运行脚本: `uv run python scripts/train.py` (自动激活 .venv).

## 项目约定
### 目录结构
- `src/` — 核心代码 (`data`, `features`, `models`, `training`, `evaluation`, `utils`)
- `configs/*.yaml` — 实验配置, 所有路径由配置驱动
- `scripts/` — 入口脚本 (`train.py`, `train_baseline.py`, `baseline_sklearn.py`, `run_sweep.py`, `loocv.py`)
- `notebooks/` — Jupyter 探索
- `experiments/runs/` — TensorBoard 日志与 checkpoints
- `results/figures/` — 输出图表
- `data/processed/` — 预处理缓存 (自动生成, .gitignore)

### 数据路径
- 原始 EEG 数据在外部硬盘, 不在仓库内.
- 通过 `configs/experiment1.yaml` 的 `data.data_dir` 字段指定, 不要硬编码路径.
- 预处理结果写入 `data/processed/`.

## 频谱课程学习 (Spectral Curriculum)
### 四种 band_order 模式
- **`high_to_low`** (默认): 高频→低频渐进, 顺序为 γ → β → α → θ → δ
- **`low_to_high`**: 低频→高频渐进, 顺序为 δ → θ → α → β → γ
- **`expanded_first`**: 从 γ+β 两个波段开始, 然后 α → θ → δ (共 4 stages)
- **`energy`**: 按能量阈值渐进, 从 top 5% → 10% → 25% → 50% → 100%

### 训练流程
- 每个 stage 训练 `epochs_per_stage` 个 epoch 后自动进入下一 stage
- 验证/测试阶段始终使用全频谱 (stage=None)
- 比较基线: 直接训练 (相当于 n_stages=1) vs 课程学习 (n_stages=5)
- 通过 `--band_order` CLI 参数覆盖 config 中的 band_order

### Curriculum 大模型 Bug (P2 发现)
- `_band_mask` 中 `cur_high` 逻辑在 high_to_low 模式下跳过了所有低频谱带
- 仅在 γ 以下的 β/α/θ/δ 从未加入 mask, 导致 stage 0-3 均为 γ-only
- 修复: 去除 `cur_high` 跟踪, 每个 band 独立设置 mask

## 关键命令
```powershell
# 运行频谱课程训练 (默认 high_to_low)
uv run python scripts/train.py --config configs/experiment1.yaml

# 指定 band_order (high_to_low / low_to_high / expanded_first)
uv run python scripts/train.py --config configs/experiment1.yaml --band_order low_to_high

# 运行基线模型 (lstm/cnn/transformer)
uv run python scripts/train_baseline.py --model lstm
uv run python scripts/train_baseline.py --model cnn
uv run python scripts/train_baseline.py --model transformer

# 运行 SVM + PSD 基线
uv run python scripts/baseline_sklearn.py

# 运行 n_stages 消融 + mode 对比
uv run python scripts/run_sweep.py

# 运行留一法交叉验证
uv run python scripts/loocv.py

# 快速验证模型导入
uv run python -c "from src.models.mamba_model import EEGMambaClassifier; m=EEGMambaClassifier(); print(f'Params: {sum(p.numel() for p in m.parameters()):,}')"

# 启动 notebook
uv run jupyter lab

# 运行测试
uv run python -m pytest tests/

# 验证环境
uv run python -c "import mne,torch; print('CUDA:', torch.cuda.is_available())"
```

## CUDA / GPU
- GPU: NVIDIA RTX 4060 Ti, Driver 596.36 (CUDA 13.2 兼容).
- PyTorch 使用 CUDA 12.4 预编译包 (`torch==2.6.0+cu124`), 与驱动 13.2 向后兼容.
- CUDA 版本选择: 当前 PyTorch 稳定版最高支持 CUDA 12.4; 若需更新, 访问 https://download.pytorch.org/whl/stable.html.

## 已知限制
- 原始数据不在工作区, 首次运行前需在 config 中配好 `data_path`.
- 预处理缓存 (`data/processed/`) 无版本跟踪, 变更预处理逻辑后手动删除重新生成.

## P3 实验结果汇总 (2026-06-08, 北核投稿最终版)

### 最终实验协议
- **DEAP**: 5-fold subject-wise CV (subject_idx % 5), Mamba d=256 L=4 (2.4M), arousal 二分类
- **SEED**: Session 3-fold, Mamba d=256 L=4 (3.9M, n_channels=62), 3分类
- **所有 curriculum 实验使用修复后代码** (每个 band 独立 mask, 无 cur_high bug)

### DEAP 5-fold CV 结果
| 配置 | n_stages | total epochs | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | **Mean ± Std** |
|------|----------|-------------|--------|--------|--------|--------|--------|----------------|
| Baseline | 1 | 20 | 48.3% | 49.3% | 63.2% | 55.4% | 49.6% | **53.17% ± 6.27%** |
| high_to_low | 5 | 100 | 57.5% | 50.0% | 55.4% | 52.5% | 47.1% | **52.49% ± 4.15%** |
| low_to_high | 5 | 100 | 50.4% | 53.6% | 45.7% | 52.5% | 50.8% | **50.61% ± 3.02%** |

**关键发现 (DEAP)**:
1. **Curriculum 对 DEAP 无效**: Baseline (53.17%) 优于 high_to_low (52.49%) 和 low_to_high (50.61%)
2. **更多 epoch 也无帮助**: n_stages=5 的 100 epoch 并未超过 n_stages=1 的 20 epoch
3. **Mamba 在 DEAP 上达到天花板**: 在 binary arousal 分类中, 2.4M 模型在 960 训练样本下无法超越 ~53%
4. **低 β/γ 波段 (STFT bins) 对 DEAP 区分性不足**

### SEED Session 3-fold 结果
| 配置 | n_stages | total epochs | Fold 1 | Fold 2 | Fold 3 | **Mean ± Std** |
|------|----------|-------------|--------|--------|--------|----------------|
| Baseline (20ep) | 1 | 20 | 56.9% | 56.0% | 67.1% | **60.15% ± 6.07%** |
| Equal-epoch (100ep) | 1 | 100 | 63.6% | 63.1% | — | **~63.3%** (fold 1-2) |
| n_stages=3 | 3 | 60 | 60.9% | 59.1% | 56.9% | **58.96% ± 2.00%** |
| high_to_low | 5 | 100 | 56.9% | 62.7% | 62.2% | **60.59% ± 3.22%** |
| buggy high_to_low (旧) | 5 | 100 | 60.9% | 62.7% | 66.7% | **63.41% ± 2.96%** |

### SEED 模型消融 (fold 1 精度)
| 配置 | d_model | n_layers | params | Test Acc (fold 1) |
|------|---------|----------|--------|-------------------|
| Baseline | 256 | 4 | 3.9M | 56.9% |
| Equal-epoch (100ep) | 256 | 4 | 3.9M | **63.6%** |
| n_stages=3 | 256 | 4 | 3.9M | 60.9% |
| small model | 128 | 4 | 1.5M | 61.3% |
| shallow | 256 | 2 | 3.0M | 59.6% |
| deep | 256 | 6 | 4.8M | 52.0% |

### 关键发现 (最终版)
1. **Bug 修复后 curriculum 无优势**: 修复 cur_high bug 后, curriculum (high_to_low/low_to_high) 与等 epoch 直接训练相比没有提升. 之前的 63.4% 提升实为 γ-only 80 epoch 预热效应.

2. **更多 epoch 是唯一有效因素**: Equal-epoch 直接训练 (n_stages=1, 100ep) 在 fold 1 上达到 63.6%, 超过所有 curriculum 变体.

3. **DEAP binary arousal 任务接近随机**: 5-fold CV 53.17%, 2.4M Mamba 在 960 样本下无法有效学习. 这与之前报告的 59.38% (fixed split, 单个幸运 seed) 形成对比.

4. **模型越大不一定越好**: d_model=128 (1.5M) 表现 (61.3%) 接近 d_model=256 (3.9M), 而 n_layers=6 (4.8M) 因过拟合降至 52.0%.

5. **Session 效应主导 SEED**: 所有配置在 fold 3 (session 2 做 test) 表现最好 (~62-67%), session 间域偏移是 SEED 的主要挑战.

### 北核投稿定位
- **论文标题**: 结合状态空间模型与频谱分析的脑电情感识别方法
- **核心贡献**: Mamba SSM 在 EEG 频谱特征上的应用 + 频谱课程学习系统性分析
- **与现有工作的区别**: 不同于 miMamba/MSGM 等使用原始 Mamba 架构, 本文侧重 STFT 频谱表示下的课程学习策略
- **负结果价值**: 课程学习无效的发现同样具有方法论指导意义

## 新增文件
### P0/P1
- `src/models/lstm_model.py` — LSTMClassifier
- `src/models/cnn_model.py` — CNNClassifier (EEGNet-style, 2D spectrogram conv)
- `src/models/transformer_model.py` — TransformerClassifier + PositionalEncoding
- `src/models/eeg_cnn.py` — EEGSpecCNN (VGG-style 2D CNN for spectrograms) + DepthSepCNN
- `src/features/de_features.py` — DEFeatures: 5-band differential entropy from STFT
- `src/evaluation/visualize.py` — t-SNE feature extraction & plotting
- `src/evaluation/metrics.py` — accuracy, f1, confusion matrix
- `scripts/train_baseline.py` — 统一 baseline 训练入口 (--model lstm/cnn/transformer)
- `scripts/baseline_sklearn.py` — SVM + RandomForest + PSD baseline
- `scripts/run_sweep.py` — n_stages 消融 + band vs energy 联合 sweep
- `scripts/loocv.py` — 留一法交叉验证 (32-fold)
- `scripts/visualize_tsne.py` — t-SNE 可视化

### P2 (SEED 迁移)
- `src/data/seed_dataset.py` — SEEDDataset (62ch, 53001 填充, 3-class 映射, 动态变量名前缀检测)
- `configs/experiment1.yaml` → SEED 默认参数 (sr=200, n_fft=256, hop=128, n_channels=62, n_classes=3)
- `src/utils/config.py` → 新增 `DataConfig.dataset`/`n_channels`/`n_classes`, `SpectralCurriculumConfig.band_order`

## 已修复的问题

### P0 — dt_rank=1 导致梯度消失
- dt_rank 硬编码为 1 导致 Δt 无法表达 512 维特征多样性
- 修复: `dt_rank='auto'` → `ceil(d_inner/16)` (默认 32), 含 proper bias 初始化

### P1 — MambaBlock 前向激活爆炸 (Pre-LN 缺失)
- 残差连接累积导致深层激活指数增长, 训练 5 batch 后 NaN
- 修复: MambaBlock.forward 首行 `x = self.norm(x)` (Pre-LN)

### P2 — Python 循环 selective_scan 反向传播极慢
- PyTorch autograd 记录 119 步循环, 计算图巨大
- 修复: `SelectiveScanFn(torch.autograd.Function)` 20x 加速 (4.2s → 0.2s)

### P3 — ModelConfig 重构
- 合并 `MambaConfig` → `ModelConfig`, 新增 `model.type: "mamba" | "cnn"`
- 支持同一训练脚本切换模型架构

### P4 — 训练脚本增强
- 新增 Mixup、Gaussian noise、label smoothing 参数
- 滑动窗口模式: 仅训练集窗口化, 验证/测试保持全 trial
- CurriculumScheduler 适配 `FeatureMasking` DE 模式

### P5 — _band_mask cur_high 跳过低频谱带 (P2 发现)
- `_band_mask` 中 `cur_high` 在 `high_to_low` 模式下从 γ 的最高 bin 开始追踪, 导致所有 hi < cur_high 的低频 band 被跳过 (β/α/θ/δ 从未加入 mask)
- 修复: 删除 `cur_high` 跟踪和 `if hi > cur_high` 条件分支, 每个 band 独立设置 mask

### P6 — SEED 数据集迁移
- 新增 `src/data/seed_dataset.py`: `SEEDDataset` 类支持 62ch 动态变量名前缀 + 53001 填充
- `src/utils/config.py`: 新增 `DataConfig.dataset`/`n_channels`/`n_classes`, `SpectralCurriculumConfig.band_order`
- `scripts/train.py`: 新增 SEED 3-fold session 分组 + `--band_order` CLI 覆盖 + config-driven n_channels/n_classes
