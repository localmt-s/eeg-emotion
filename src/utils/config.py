import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SpectralCurriculumConfig:
    mode: str = 'band'
    band_order: str = 'high_to_low'
    sr: int = 128
    n_fft: int = 128
    hop_length: int = 64
    n_stages: int = 5


@dataclass
class ModelConfig:
    type: str = 'mamba'  # 'mamba' | 'cnn'
    d_model: int = 256
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dt_rank: int = 0  # 0 means 'auto'
    n_layers: int = 4
    dropout: float = 0.3
    use_channel_attn: bool = False


@dataclass
class AugmentationConfig:
    window_size: int = 0
    stride: int = 0
    mixup_alpha: float = 0.0
    noise_std: float = 0.0


@dataclass
class TrainingConfig:
    batch_size: int = 32
    lr: float = 0.001
    weight_decay: float = 0.0001
    epochs_per_stage: int = 20
    schedule_type: str = 'step'
    device: str = 'cuda'
    log_interval: int = 5
    save_dir: str = 'experiments/runs/spectral_curriculum'
    feature_type: str = 'de'
    label_smoothing: float = 0.0


@dataclass
class DataConfig:
    data_dir: str = 'D:/EEG_datasets/data_preprocessed_matlab'
    dataset: str = 'seed'
    target: str = 'emotion'
    n_channels: int = 62
    n_classes: int = 3
    threshold: float = 5.0
    remove_baseline: bool = True
    num_workers: int = 0
    balanced: bool = False


@dataclass
class MaskingConfig:
    enabled: bool = False
    energy_ratio: float = 0.25
    weak_band_prob: float = 0.5
    random_block_ratio: float = 0.15


@dataclass
class AugmentationV2Config:
    freq_shift: int = 0
    time_mask_ratio: float = 0.0


@dataclass
class StateConfig:
    enabled: bool = False
    n_states: int = 4
    temperature: float = 1.0
    hard: bool = False
    per_timestep: bool = True
    proj_dim: int = 0
    shared_hidden: int = 128
    reg_entropy: float = 0.0
    reg_diversity: float = 0.0
    reg_load_balance: float = 0.0


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    curriculum: SpectralCurriculumConfig = field(default_factory=SpectralCurriculumConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)


def load_config(path: str) -> ExperimentConfig:
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f)

    cfg = ExperimentConfig()

    if 'data' in raw:
        for k, v in raw['data'].items():
            setattr(cfg.data, k, v)
    if 'training' in raw:
        for k, v in raw['training'].items():
            setattr(cfg.training, k, v)
    if 'curriculum' in raw:
        for k, v in raw['curriculum'].items():
            setattr(cfg.curriculum, k, v)
    if 'model' in raw:
        for k, v in raw['model'].items():
            setattr(cfg.model, k, v)
    if 'augmentation' in raw:
        for k, v in raw['augmentation'].items():
            setattr(cfg.augmentation, k, v)

    if 'masking' in raw:
        if not hasattr(cfg, 'masking'):
            cfg.masking = MaskingConfig()
        for k, v in raw['masking'].items():
            setattr(cfg.masking, k, v)
    if 'augmentation_v2' in raw:
        if not hasattr(cfg, 'augmentation_v2'):
            cfg.augmentation_v2 = AugmentationV2Config()
        for k, v in raw['augmentation_v2'].items():
            setattr(cfg.augmentation_v2, k, v)
    if 'state' in raw:
        if not hasattr(cfg, 'state'):
            cfg.state = StateConfig()
        for k, v in raw['state'].items():
            setattr(cfg.state, k, v)

    return cfg
