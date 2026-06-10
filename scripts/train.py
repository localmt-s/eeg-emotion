import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.utils.config import load_config, ExperimentConfig
from src.data.dataset import create_dataloaders as deap_create_dataloaders
from src.data.seed_dataset import seed_create_dataloaders
from src.features.spectral_clamp import SpectralClamping
from src.training.trainer import CurriculumScheduler, train_model
from src.augmentation.spectrogram_aug import frequency_shift, time_masking


def build_model(cfg, n_freqs):
    if cfg.model.type == 'cnn':
        from src.models.eeg_cnn import EEGSpecCNN
        model = EEGSpecCNN(
            n_channels=cfg.data.n_channels,
            n_freqs=n_freqs,
            n_classes=cfg.data.n_classes,
            dropout=cfg.model.dropout,
        )
    else:
        from src.models.mamba_model import EEGMambaClassifier
        dt_rank = cfg.model.dt_rank if cfg.model.dt_rank > 0 else 'auto'
        model = EEGMambaClassifier(
            n_channels=cfg.data.n_channels,
            n_freqs=n_freqs,
            d_model=cfg.model.d_model,
            d_state=cfg.model.d_state,
            d_conv=cfg.model.d_conv,
            expand=cfg.model.expand,
            dt_rank=dt_rank,
            n_layers=cfg.model.n_layers,
            n_classes=cfg.data.n_classes,
            dropout=cfg.model.dropout,
            use_channel_attn=cfg.model.use_channel_attn,
        )
    return model


def make_clamp_fn(cfg):
    if cfg.training.feature_type == 'de':
        from src.features.spectral_clamp import FeatureMasking
        return FeatureMasking(
            feature_type='de',
            sr=cfg.curriculum.sr,
            n_fft=cfg.curriculum.n_fft,
            hop_length=cfg.curriculum.hop_length,
            n_stages=cfg.curriculum.n_stages,
        )
    return SpectralClamping(
        mode=cfg.curriculum.mode,
        band_order=cfg.curriculum.band_order,
        sr=cfg.curriculum.sr,
        n_fft=cfg.curriculum.n_fft,
        hop_length=cfg.curriculum.hop_length,
        n_stages=cfg.curriculum.n_stages,
    )


def run_single(cfg, device, train_loader, val_loader, test_loader, pretrained_path=None):
    n_freqs = 5 if cfg.training.feature_type == 'de' else cfg.curriculum.n_fft // 2 + 1
    model = build_model(cfg, n_freqs)

    if pretrained_path and Path(pretrained_path).exists():
        state = torch.load(pretrained_path, map_location=device, weights_only=True)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in state.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        print(f'Loaded pretrained weights from {pretrained_path} ({len(pretrained_dict)}/{len(model_dict)} layers matched)',
              flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model params: {n_params:,}', flush=True)

    clamp_fn = make_clamp_fn(cfg)
    scheduler = CurriculumScheduler(
        n_stages=cfg.curriculum.n_stages,
        epochs_per_stage=cfg.training.epochs_per_stage,
        schedule_type=cfg.training.schedule_type,
    )

    aug_v2 = getattr(cfg, 'augmentation_v2', None)

    train_model(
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
        mixup_alpha=cfg.augmentation.mixup_alpha,
        label_smoothing=cfg.training.label_smoothing,
        noise_std=cfg.augmentation.noise_std,
        freq_shift=aug_v2.freq_shift if aug_v2 else 0,
        time_mask_ratio=aug_v2.time_mask_ratio if aug_v2 else 0.0,
    )

    test_acc = evaluate(model, test_loader, clamp_fn, device, stage=None)
    print(f'Test accuracy (full spectrum): {test_acc:.4f}', flush=True)
    return test_acc


def evaluate(model, loader, clamp_fn, device, stage=None):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            spec = clamp_fn(x, stage)
            logits = model(spec)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total


def main(config_path: str, band_order: str = None, n_stages: int = None, epochs: int = None, max_folds: int = None, pretrained: str = None):
    cfg: ExperimentConfig = load_config(config_path)
    if band_order is not None:
        cfg.curriculum.band_order = band_order
    if n_stages is not None:
        cfg.curriculum.n_stages = n_stages
    if epochs is not None:
        cfg.training.epochs_per_stage = epochs
    device = torch.device(cfg.training.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)
    print(f'Dataset: {cfg.data.dataset}', flush=True)
    print(f'Feature type: {cfg.training.feature_type}', flush=True)
    print(f'n_stages: {cfg.curriculum.n_stages}', flush=True)
    print(f'band_order: {cfg.curriculum.band_order}', flush=True)

    use_windowed = cfg.training.feature_type == 'de'
    if cfg.augmentation.window_size > 0 and not use_windowed:
        use_windowed = True

    if cfg.data.dataset == 'seed':
        folds = [(2, 1, 0), (0, 2, 1), (1, 0, 2)]
        if max_folds is not None:
            folds = folds[:max_folds]
        test_accs = []
        for fold_idx, (train_sess, val_sess, test_sess) in enumerate(folds):
            print(f'\n========== Fold {fold_idx + 1}/{len(folds)} '
                  f'(train=session{train_sess}, val=session{val_sess}, test=session{test_sess}) ==========',
                  flush=True)
            train_loader, val_loader, test_loader = seed_create_dataloaders(
                data_dir=cfg.data.data_dir,
                train_sessions=[train_sess],
                val_sessions=[val_sess],
                test_sessions=[test_sess],
                batch_size=cfg.training.batch_size,
                num_workers=cfg.data.num_workers,
            )
            print(f'Train: {len(train_loader.dataset)}, '
                  f'Val: {len(val_loader.dataset)}, '
                  f'Test: {len(test_loader.dataset)}', flush=True)
            acc = run_single(cfg, device, train_loader, val_loader, test_loader, pretrained_path=pretrained)
            test_accs.append(acc)

        test_accs = torch.tensor(test_accs)
        print(f'\n=== 3-Fold Results ===', flush=True)
        print(f'Folds: {test_accs.tolist()}', flush=True)
        print(f'Mean: {test_accs.mean():.4f} \u00b1 {test_accs.std():.4f}', flush=True)
    else:
        all_subjects = list(range(1, 33))
        n_folds = 5 if max_folds is None else max_folds
        test_accs = []
        for fold in range(n_folds):
            test_subjects = [s for s in all_subjects if s % 5 == fold]
            remaining = [s for s in all_subjects if s % 5 != fold]
            val_subjects = [s for s in remaining if s % 5 == ((fold + 1) % 5)]
            train_subjects = [s for s in remaining if s % 5 not in [fold, (fold + 1) % 5]]
            print(f'\n========== Fold {fold + 1}/5 '
                  f'(train={len(train_subjects)} subj, val={len(val_subjects)} subj, test={len(test_subjects)} subj) ==========',
                  flush=True)
            train_loader, val_loader, test_loader = deap_create_dataloaders(
                data_dir=cfg.data.data_dir,
                batch_size=cfg.training.batch_size,
                target=cfg.data.target,
                threshold=cfg.data.threshold,
                num_workers=cfg.data.num_workers,
                balanced=cfg.data.balanced,
                windowed=use_windowed,
                window_size=cfg.augmentation.window_size,
                stride=cfg.augmentation.stride,
                val_subjects=val_subjects,
                test_subjects=test_subjects,
            )
            print(f'Train: {len(train_loader.dataset)}, '
                  f'Val: {len(val_loader.dataset)}, '
                  f'Test: {len(test_loader.dataset)}', flush=True)
            acc = run_single(cfg, device, train_loader, val_loader, test_loader, pretrained_path=pretrained)
            test_accs.append(acc)

        test_accs = torch.tensor(test_accs)
        print(f'\n=== 5-Fold CV Results ===', flush=True)
        print(f'Folds: {test_accs.tolist()}', flush=True)
        print(f'Mean: {test_accs.mean():.4f} \u00b1 {test_accs.std():.4f}', flush=True)
        return test_accs


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/experiment1.yaml')
    parser.add_argument('--band_order', type=str, default=None,
                        help='Override curriculum band_order (high_to_low, low_to_high, expanded_first)')
    parser.add_argument('--n_stages', type=int, default=None,
                        help='Override n_stages')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override epochs_per_stage')
    parser.add_argument('--max_folds', type=int, default=None,
                        help='Limit number of folds (SEED: 1-3, DEAP: 1-5)')
    parser.add_argument('--pretrained', type=str, default=None,
                        help='Path to pretrained checkpoint for weight initialization')
    args = parser.parse_args()
    main(args.config, args.band_order, args.n_stages, args.epochs, args.max_folds, args.pretrained)
