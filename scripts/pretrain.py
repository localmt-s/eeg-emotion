import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils.config import load_config
from src.data.dataset import create_dataloaders as deap_create_dataloaders
from src.data.seed_dataset import seed_create_dataloaders
from src.models.mamba_model import EEGMambaForPretrain
from src.features.masked_spectrogram import CombinedMasking


def stft_transform(x, n_fft, hop_length, sr):
    B, C, T = x.shape
    x_flat = x.reshape(B * C, T)
    spec = torch.stft(
        x_flat, n_fft=n_fft, hop_length=hop_length,
        win_length=n_fft, window=torch.hann_window(n_fft, device=x.device),
        return_complex=True, center=True, pad_mode='reflect',
    )
    _, F, T_frames = spec.shape
    return spec.abs().reshape(B, C, F, T_frames)


def pretrain_epoch(model, loader, masking_fn, criterion, optimizer, device,
                   n_fft=128, hop_length=64, max_grad_norm=1.0):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x, y in loader:
        x = x.to(device)
        spec = stft_transform(x, n_fft, hop_length, None)
        masked_spec, mask_1d = masking_fn(spec)

        B, C, F, T = spec.shape

        target_norm = model.log_normalize(spec)
        target = target_norm.permute(0, 3, 1, 2).reshape(B, T, C * F)
        mask_seq = mask_1d.unsqueeze(1).unsqueeze(2).expand(-1, T, C, -1)
        mask_seq = mask_seq.reshape(B, T, C * F)

        pred = model.reconstruct(masked_spec)

        element_loss = criterion(pred * (1 - mask_seq), target * (1 - mask_seq))
        loss = element_loss.sum() / (1 - mask_seq).sum().clamp(min=1)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        total_samples += x.size(0)

    return total_loss / total_samples


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/experiment1.yaml')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--save_dir', type=str, default='experiments/runs/pretrain')
    parser.add_argument('--energy_ratio', type=float, default=0.25)
    parser.add_argument('--weak_band_prob', type=float, default=0.5)
    parser.add_argument('--random_block_ratio', type=float, default=0.15)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)
    print(f'Dataset: {cfg.data.dataset}', flush=True)
    print(f'Pretrain epochs: {args.epochs}', flush=True)

    if cfg.data.dataset == 'seed':
        train_loader, _, _ = seed_create_dataloaders(
            data_dir=cfg.data.data_dir,
            train_sessions=[0, 1, 2],
            val_sessions=[0],
            test_sessions=[0],
            batch_size=cfg.training.batch_size,
            num_workers=cfg.data.num_workers,
        )
    else:
        train_loader, _, _ = deap_create_dataloaders(
            data_dir=cfg.data.data_dir,
            batch_size=cfg.training.batch_size,
            target=cfg.data.target,
            threshold=cfg.data.threshold,
            num_workers=cfg.data.num_workers,
            balanced=cfg.data.balanced,
        )
    print(f'Train samples: {len(train_loader.dataset)}', flush=True)

    n_freqs = cfg.curriculum.n_fft // 2 + 1

    model = EEGMambaForPretrain(
        n_channels=cfg.data.n_channels,
        n_freqs=n_freqs,
        d_model=cfg.model.d_model,
        d_state=cfg.model.d_state,
        d_conv=cfg.model.d_conv,
        expand=cfg.model.expand,
        dt_rank='auto' if cfg.model.dt_rank == 0 else cfg.model.dt_rank,
        n_layers=cfg.model.n_layers,
        dropout=cfg.model.dropout,
        use_channel_attn=cfg.model.use_channel_attn,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model params: {n_params:,}', flush=True)

    masking_fn = CombinedMasking(
        n_fft=cfg.curriculum.n_fft,
        sr=cfg.curriculum.sr,
        energy_ratio=args.energy_ratio,
        weak_band_prob=args.weak_band_prob,
        random_block_ratio=args.random_block_ratio,
    )

    criterion = nn.MSELoss(reduction='none')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        loss = pretrain_epoch(
            model, train_loader, masking_fn, criterion, optimizer, device,
            n_fft=cfg.curriculum.n_fft, hop_length=cfg.curriculum.hop_length,
        )

        if epoch == 1 or epoch % 10 == 0:
            print(f'Epoch {epoch:3d}/{args.epochs} | Reconstruction Loss: {loss:.6f}', flush=True)

        if epoch % 50 == 0:
            torch.save(model.state_dict(), save_dir / f'pretrain_epoch_{epoch}.pt')

    torch.save(model.state_dict(), save_dir / 'pretrain_final.pt')
    print(f'Pretrain complete. Model saved to {save_dir}', flush=True)


if __name__ == '__main__':
    main()
