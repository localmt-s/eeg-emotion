import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.utils.config import load_config
from src.data.dataset import create_dataloaders
from src.features.spectral_clamp import SpectralClamping
from src.models.mamba_model import EEGMambaClassifier
from src.training.trainer import CurriculumScheduler, train_model, evaluate


def run_experiment(n_stages, label):
    cfg = load_config('configs/experiment1.yaml')
    cfg.curriculum.n_stages = n_stages
    cfg.training.epochs_per_stage = 100 // n_stages  # keep total epochs = 100
    cfg.training.save_dir = f'experiments/runs/{label}'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=cfg.data.data_dir,
        batch_size=cfg.training.batch_size,
        target=cfg.data.target,
        threshold=cfg.data.threshold,
        num_workers=cfg.data.num_workers,
        balanced=cfg.data.balanced,
    )

    n_freqs = cfg.curriculum.n_fft // 2 + 1
    dt_rank = cfg.mamba.dt_rank if cfg.mamba.dt_rank > 0 else 'auto'

    model = EEGMambaClassifier(
        n_channels=32, n_freqs=n_freqs,
        d_model=cfg.mamba.d_model, d_state=cfg.mamba.d_state,
        d_conv=cfg.mamba.d_conv, expand=cfg.mamba.expand,
        dt_rank=dt_rank, n_layers=cfg.mamba.n_layers,
        n_classes=2, dropout=cfg.mamba.dropout,
    )

    clamp_fn = SpectralClamping(
        mode=cfg.curriculum.mode, sr=cfg.curriculum.sr,
        n_fft=cfg.curriculum.n_fft, hop_length=cfg.curriculum.hop_length,
        n_stages=cfg.curriculum.n_stages,
    )

    scheduler = CurriculumScheduler(
        n_stages=cfg.curriculum.n_stages,
        epochs_per_stage=cfg.training.epochs_per_stage,
        schedule_type=cfg.training.schedule_type,
    )

    total_epochs = scheduler.total_epochs()
    print(f'\n{"="*60}', flush=True)
    print(f'Running: {label} (n_stages={n_stages}, total_epochs={total_epochs})', flush=True)
    print(f'{"="*60}', flush=True)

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
        save_dir=cfg.training.save_dir,
    )

    test_acc = evaluate(model, test_loader, clamp_fn, device, stage=None)
    best_val = max(history['val_acc'])
    final_train = history['train_acc'][-1]

    print(f'\n[{label}] Final train: {final_train:.4f}, Best val: {best_val:.4f}, Test: {test_acc:.4f}', flush=True)

    return {
        'label': label,
        'n_stages': n_stages,
        'best_val_acc': best_val,
        'test_acc': test_acc,
        'final_train_acc': final_train,
        'train_acc': history['train_acc'],
        'val_acc': history['val_acc'],
    }


if __name__ == '__main__':
    results = []
    results.append(run_experiment(n_stages=1, label='baseline_1stage'))
    results.append(run_experiment(n_stages=5, label='curriculum_5stages'))

    print(f'\n{"="*60}', flush=True)
    print('SUMMARY', flush=True)
    print(f'{"="*60}', flush=True)
    print(f'{"Config":<25} {"Train":<10} {"Best Val":<10} {"Test":<10}', flush=True)
    print('-' * 55, flush=True)
    for r in results:
        print(f'{r["label"]:<25} {r["final_train_acc"]:<10.4f} {r["best_val_acc"]:<10.4f} {r["test_acc"]:<10.4f}', flush=True)
