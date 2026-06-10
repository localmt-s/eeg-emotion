import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.utils.config import load_config
from src.data.dataset import create_dataloaders
from src.features.spectral_clamp import SpectralClamping
from src.models.mamba_model import EEGMambaClassifier
from src.evaluation.visualize import compare_stage_features, extract_features, plot_tsne


def main():
    cfg = load_config('configs/experiment1.yaml')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_freqs = cfg.curriculum.n_fft // 2 + 1

    _, _, test_loader = create_dataloaders(
        data_dir=cfg.data.data_dir,
        batch_size=cfg.training.batch_size,
        target=cfg.data.target,
        threshold=cfg.data.threshold,
    )

    clamp_fn = SpectralClamping(
        mode=cfg.curriculum.mode, sr=cfg.curriculum.sr,
        n_fft=cfg.curriculum.n_fft, hop_length=cfg.curriculum.hop_length,
        n_stages=cfg.curriculum.n_stages,
    )

    model = EEGMambaClassifier(
        n_channels=32, n_freqs=n_freqs,
        d_model=cfg.mamba.d_model, d_state=cfg.mamba.d_state,
        d_conv=cfg.mamba.d_conv, expand=cfg.mamba.expand,
        dt_rank='auto', n_layers=cfg.mamba.n_layers,
        n_classes=2, dropout=cfg.mamba.dropout,
    )

    ckpt = torch.load('experiments/runs/n5_band/best_model.pt', map_location=device, weights_only=True)
    model.load_state_dict(ckpt)
    model.to(device)
    print(f'Loaded n5_band model from checkpoint', flush=True)

    compare_stage_features(model, test_loader, clamp_fn, device, n_stages=5, save_dir='results/figures/curriculum')

    baseline = EEGMambaClassifier(
        n_channels=32, n_freqs=n_freqs,
        d_model=cfg.mamba.d_model, d_state=cfg.mamba.d_state,
        d_conv=cfg.mamba.d_conv, expand=cfg.mamba.expand,
        dt_rank='auto', n_layers=cfg.mamba.n_layers,
        n_classes=2, dropout=cfg.mamba.dropout,
    )
    ckpt_b = torch.load('experiments/runs/n1_band/best_model.pt', map_location=device, weights_only=True)
    baseline.load_state_dict(ckpt_b)
    baseline.to(device)
    print(f'Loaded n1_band (baseline) model', flush=True)

    full_clamp = SpectralClamping(
        mode='band', sr=cfg.curriculum.sr,
        n_fft=cfg.curriculum.n_fft, hop_length=cfg.curriculum.hop_length,
        n_stages=1,
    )
    feats_b, labels_b = extract_features(baseline, test_loader, full_clamp, device, stage=None)
    plot_tsne(feats_b, labels_b, 'Baseline (1 stage, full spectrum)',
              'results/figures/tsne_baseline.png')

    print('All t-SNE plots saved to results/figures/', flush=True)


if __name__ == '__main__':
    main()
