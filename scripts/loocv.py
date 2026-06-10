import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
from torch.utils.data import DataLoader

from src.utils.config import load_config
from src.data.dataset import DEAPDataset
from src.features.spectral_clamp import SpectralClamping
from src.models.mamba_model import EEGMambaClassifier
from src.training.trainer import CurriculumScheduler, train_model, evaluate


def run_loocv(config_path='configs/experiment1.yaml', epochs_per_stage=20):
    cfg = load_config(config_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_freqs = cfg.curriculum.n_fft // 2 + 1
    dt_rank = cfg.mamba.dt_rank if cfg.mamba.dt_rank > 0 else 'auto'

    all_subjects = list(range(1, 33))
    test_accs = []

    for test_subj in all_subjects:
        remaining = [s for s in all_subjects if s != test_subj]
        val_subj = remaining[0]
        train_subjs = remaining[1:]

        print(f'\n{"="*60}', flush=True)
        print(f'Fold: test={test_subj}, val={val_subj}, train={len(train_subjs)} subjects', flush=True)

        train_set = DEAPDataset(
            cfg.data.data_dir, subjects=train_subjs,
            target=cfg.data.target, threshold=cfg.data.threshold,
        )
        val_set = DEAPDataset(
            cfg.data.data_dir, subjects=[val_subj],
            target=cfg.data.target, threshold=cfg.data.threshold,
        )
        test_set = DEAPDataset(
            cfg.data.data_dir, subjects=[test_subj],
            target=cfg.data.target, threshold=cfg.data.threshold,
        )

        train_loader = DataLoader(
            train_set, batch_size=cfg.training.batch_size,
            shuffle=True, num_workers=cfg.data.num_workers, pin_memory=True,
        )
        val_loader = DataLoader(
            val_set, batch_size=cfg.training.batch_size,
            shuffle=False, num_workers=cfg.data.num_workers, pin_memory=True,
        )
        test_loader = DataLoader(
            test_set, batch_size=cfg.training.batch_size,
            shuffle=False, num_workers=cfg.data.num_workers, pin_memory=True,
        )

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
            epochs_per_stage=epochs_per_stage,
            schedule_type=cfg.training.schedule_type,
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
            save_dir=f'experiments/runs/loocv/test_{test_subj:02d}',
        )

        test_acc = evaluate(model, test_loader, clamp_fn, device, stage=None)
        test_accs.append(test_acc)
        print(f'Test subject {test_subj:02d}: {test_acc:.4f}', flush=True)

    print(f'\n{"="*60}', flush=True)
    print('LOOCV RESULTS', flush=True)
    print(f'{"="*60}', flush=True)
    for subj, acc in zip(all_subjects, test_accs):
        print(f'  Subject {subj:02d}: {acc:.4f}', flush=True)
    mean_acc = np.mean(test_accs)
    std_acc = np.std(test_accs)
    print(f'\nMean test accuracy: {mean_acc:.4f} +/- {std_acc:.4f}', flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/experiment1.yaml')
    parser.add_argument('--epochs_per_stage', type=int, default=10)
    args = parser.parse_args()
    run_loocv(args.config, args.epochs_per_stage)
