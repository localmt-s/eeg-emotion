import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.utils.config import load_config, ExperimentConfig
from src.data.dataset import create_dataloaders
from src.features.spectral_clamp import SpectralClamping
from src.training.trainer import CurriculumScheduler, train_model

MODEL_REGISTRY = {}


def register(name):
    def wrapper(cls):
        MODEL_REGISTRY[name] = cls
        return cls
    return wrapper


@register('lstm')
def build_lstm(cfg):
    from src.models.lstm_model import LSTMClassifier
    return LSTMClassifier(
        n_channels=32, n_freqs=cfg.curriculum.n_fft // 2 + 1,
        d_model=128, n_layers=2, n_classes=2, dropout=cfg.mamba.dropout,
    )


@register('cnn')
def build_cnn(cfg):
    from src.models.cnn_model import CNNClassifier
    return CNNClassifier(
        n_channels=32, n_freqs=cfg.curriculum.n_fft // 2 + 1,
        n_classes=2, dropout=cfg.mamba.dropout,
    )


@register('transformer')
def build_transformer(cfg):
    from src.models.transformer_model import TransformerClassifier
    return TransformerClassifier(
        n_channels=32, n_freqs=cfg.curriculum.n_fft // 2 + 1,
        d_model=128, n_heads=4, n_layers=2, n_classes=2, dropout=cfg.mamba.dropout,
    )


def main(model_name: str, config_path: str):
    cfg: ExperimentConfig = load_config(config_path)

    device = torch.device(cfg.training.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)
    print(f'Model: {model_name}', flush=True)

    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=cfg.data.data_dir,
        batch_size=cfg.training.batch_size,
        target=cfg.data.target,
        threshold=cfg.data.threshold,
        num_workers=cfg.data.num_workers,
        balanced=cfg.data.balanced,
    )
    print(f'Train: {len(train_loader.dataset)}, '
          f'Val: {len(val_loader.dataset)}, '
          f'Test: {len(test_loader.dataset)}', flush=True)

    build_fn = MODEL_REGISTRY.get(model_name)
    if build_fn is None:
        raise ValueError(f'Unknown model: {model_name}. Options: {list(MODEL_REGISTRY.keys())}')
    model = build_fn(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model params: {n_params:,}', flush=True)

    clamp_fn = SpectralClamping(
        mode=cfg.curriculum.mode,
        sr=cfg.curriculum.sr,
        n_fft=cfg.curriculum.n_fft,
        hop_length=cfg.curriculum.hop_length,
        n_stages=1,
    )

    scheduler = CurriculumScheduler(
        n_stages=1,
        epochs_per_stage=100,
        schedule_type='step',
    )

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        clamp_fn=clamp_fn,
        scheduler=scheduler,
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
        device=device,
        log_interval=cfg.training.log_interval,
        save_dir=f'experiments/runs/baseline_{model_name}',
    )

    from src.training.trainer import evaluate
    test_acc = evaluate(model, test_loader, clamp_fn, device, stage=None)
    print(f'\nTest accuracy (full spectrum): {test_acc:.4f}')

    return history, test_acc


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True,
                        choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument('--config', type=str, default='configs/experiment1.yaml')
    args = parser.parse_args()
    main(args.model, args.config)
