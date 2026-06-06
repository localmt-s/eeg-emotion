# AGENTS.md — EEG 情感识别 (EEG-EMOTION)

## 环境管理
- 包管理: `uv` (v0.9.5), 不要用 pip.
- 虚拟环境: `.venv/` (由 uv 自动管理), 无需手动创建/激活.
- Python: 3.11 (通过 `.python-version` 固定).
- 新增依赖: `uv add <包名>`, 不要手动编辑 `pyproject.toml`.
- 运行脚本: `uv run python scripts/train.py` (自动激活 .venv).

## 项目约定
### 目录结构
- `src/` — 核心代码 (`data`, `features`, `models`, `training`, `evaluation`)
- `configs/*.yaml` — 实验配置, 所有路径由配置驱动
- `scripts/` — 入口脚本 (`train.py`, `evaluate.py`)
- `notebooks/` — Jupyter 探索
- `experiments/runs/` — TensorBoard 日志与 checkpoints
- `results/figures/` — 输出图表
- `data/processed/` — 预处理缓存 (自动生成, .gitignore)

### 数据路径
- 原始 EEG 数据在外部硬盘, 不在仓库内.
- 通过 `configs/default.yaml` 的 `data_path` 字段指定, 不要硬编码路径.
- 预处理结果写入 `data/processed/`.

## 关键命令
```powershell
# 运行训练
uv run python scripts/train.py --config configs/experiment1.yaml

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
