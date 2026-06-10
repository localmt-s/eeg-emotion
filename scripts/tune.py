import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from itertools import product
from src.utils.config import load_config
from src.data.dataset import create_dataloaders
from src.features.spectral_clamp import SpectralClamping
from src.models.mamba_model import EEGMambaClassifier
from src.training.trainer import CurriculumScheduler, train_model, evaluate


def run_trial(lr, weight_decay, dropout, label):
    cfg = load_config('configs/experiment1.yaml')
    cfg.training.lr = lr
    cfg.training.weight_decay = weight_decay
    cfg.mamba.dropout = dropout
    cfg.training.save_dir = f'experiments/runs/tune_{label}'
    cfg.training.epochs_per_stage = 5
    cfg.curriculum.n_stages = 3
    cfg.training.log_interval = 5

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=cfg.data.data_dir, batch_size=cfg.training.batch_size,
        target=cfg.data.target, threshold=cfg.data.threshold,
        num_workers=cfg.data.num_workers, balanced=cfg.data.balanced,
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
    print(f'\n--- Trial {label}: lr={lr}, wd={weight_decay}, dropout={dropout} ---', flush=True)

    history = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader,
        clamp_fn=clamp_fn, scheduler=scheduler,
        lr=lr, weight_decay=weight_decay, device=device,
        log_interval=cfg.training.log_interval, save_dir=cfg.training.save_dir,
    )

    test_acc = evaluate(model, test_loader, clamp_fn, device, stage=None)
    best_val = max(history['val_acc'])

    print(f'  Result: final_train={history["train_acc"][-1]:.4f}, best_val={best_val:.4f}, test={test_acc:.4f}', flush=True)

    return {
        'lr': lr, 'weight_decay': weight_decay, 'dropout': dropout,
        'best_val_acc': best_val, 'test_acc': test_acc,
    }


if __name__ == '__main__':
    grid = {
        'lr': [3e-4, 1e-3],
        'weight_decay': [1e-5, 1e-4],
        'dropout': [0.2, 0.4],
    }

    results = []
    for i, (lr, wd, dp) in enumerate(product(grid['lr'], grid['weight_decay'], grid['dropout'])):
        r = run_trial(lr, wd, dp, f'trial{i}')
        results.append(r)

    results.sort(key=lambda r: r['best_val_acc'], reverse=True)

    print(f'\n{"="*70}', flush=True)
    print('TUNING RESULTS (sorted by best val acc)', flush=True)
    print(f'{"="*70}', flush=True)
    print(f'{"Rank":<5} {"lr":<10} {"wd":<12} {"dropout":<10} {"best_val":<10} {"test":<10}', flush=True)
    print('-' * 60, flush=True)
    for rank, r in enumerate(results, 1):
        print(f'{rank:<5} {r["lr"]:<10} {r["weight_decay"]:<12} {r["dropout"]:<10} {r["best_val_acc"]:<10.4f} {r["test_acc"]:<10.4f}', flush=True)
