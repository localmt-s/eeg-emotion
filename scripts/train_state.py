import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from src.utils.config import load_config, ExperimentConfig
from src.data.dataset import create_dataloaders as deap_create_dataloaders
from src.data.seed_dataset import seed_create_dataloaders
from src.features.spectral_clamp import SpectralClamping
from src.training.trainer import evaluate


def build_state_model(cfg, n_freqs):
    from src.models.state_model import EEGMambaStateClassifier
    dt_rank = cfg.model.dt_rank if cfg.model.dt_rank > 0 else 'auto'
    sc = cfg.state
    model = EEGMambaStateClassifier(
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
        n_states=sc.n_states,
        temperature=sc.temperature,
        hard=sc.hard,
        per_timestep=sc.per_timestep,
        proj_dim=sc.proj_dim,
        shared_hidden=sc.shared_hidden,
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


def train_state_epoch(model, loader, criterion, optimizer, clamp_fn, device,
                      max_grad_norm=1.0, reg_entropy=0.0, reg_diversity=0.0,
                      reg_load_balance=0.0):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    total_entropy = 0.0
    total_diversity = 0.0
    total_load_entropy = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        spec = clamp_fn(x, None)

        logits, weights, reg_info = model(spec, return_state_stats=True)

        reg_loss = 0.0
        reg_loss += reg_entropy * reg_info['entropy']
        reg_loss -= reg_diversity * reg_info['diversity']
        reg_loss += reg_load_balance * (math.log(model.state_matrix.n_states) - reg_info['load_entropy'])

        ce_loss = criterion(logits, y)
        loss = ce_loss + reg_loss

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        total_entropy += reg_info['entropy'].item() * x.size(0)
        total_diversity += reg_info['diversity'].item() * x.size(0)
        total_load_entropy += reg_info['load_entropy'].item() * x.size(0)

    n = max(total, 1)
    return {
        'loss': total_loss / n,
        'acc': correct / n,
        'entropy': total_entropy / n,
        'diversity': total_diversity / n,
        'load_entropy': total_load_entropy / n,
    }


def run_single(cfg, device, train_loader, val_loader, test_loader):
    n_freqs = 5 if cfg.training.feature_type == 'de' else cfg.curriculum.n_fft // 2 + 1
    model = build_state_model(cfg, n_freqs)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model params: {n_params:,}', flush=True)

    clamp_fn = make_clamp_fn(cfg)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.training.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.training.lr,
                            weight_decay=cfg.training.weight_decay)

    total_epochs = cfg.training.epochs_per_stage
    sc = cfg.state
    best_val_acc = 0.0

    for epoch in range(1, total_epochs + 1):
        train_stats = train_state_epoch(
            model, train_loader, criterion, optimizer, clamp_fn, device,
            reg_entropy=sc.reg_entropy,
            reg_diversity=sc.reg_diversity,
            reg_load_balance=sc.reg_load_balance,
        )
        val_acc = evaluate(model, val_loader, clamp_fn, device, stage=None)

        if val_acc > best_val_acc:
            best_val_acc = val_acc

        if epoch == 1 or epoch % cfg.training.log_interval == 0:
            print(
                f'Epoch {epoch:3d}/{total_epochs} | '
                f'Train Loss: {train_stats["loss"]:.4f} | '
                f'Train Acc: {train_stats["acc"]:.4f} | '
                f'Val Acc: {val_acc:.4f} | '
                f'H(p): {train_stats["entropy"]:.3f} | '
                f'Div: {train_stats["diversity"]:.3f}',
                flush=True,
            )

    print(f'Best val acc: {best_val_acc:.4f}', flush=True)
    test_acc = evaluate(model, test_loader, clamp_fn, device, stage=None)
    print(f'Test accuracy: {test_acc:.4f}', flush=True)
    return test_acc


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/experiment1.yaml')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--max_folds', type=int, default=None)
    parser.add_argument('--n_states', type=int, default=None)
    parser.add_argument('--temperature', type=float, default=None)
    parser.add_argument('--hard', action='store_true', default=None)
    parser.add_argument('--no_per_timestep', dest='per_timestep', action='store_false', default=None)
    parser.add_argument('--proj_dim', type=int, default=None)
    parser.add_argument('--reg_entropy', type=float, default=None)
    parser.add_argument('--reg_diversity', type=float, default=None)
    parser.add_argument('--reg_load_balance', type=float, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.training.epochs_per_stage = args.epochs

    sc = cfg.state
    if args.n_states is not None:
        sc.n_states = args.n_states
    if args.temperature is not None:
        sc.temperature = args.temperature
    if args.hard is not None:
        sc.hard = args.hard
    if args.per_timestep is not None:
        sc.per_timestep = args.per_timestep
    if args.proj_dim is not None:
        sc.proj_dim = args.proj_dim
    if args.reg_entropy is not None:
        sc.reg_entropy = args.reg_entropy
    if args.reg_diversity is not None:
        sc.reg_diversity = args.reg_diversity
    if args.reg_load_balance is not None:
        sc.reg_load_balance = args.reg_load_balance
    if args.save_dir is not None:
        cfg.training.save_dir = args.save_dir

    if not cfg.state.enabled:
        print('State module not enabled in config. Set state.enabled: true', flush=True)
        return

    device = torch.device(cfg.training.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)
    print(f'Dataset: {cfg.data.dataset}', flush=True)
    print(f'States: K={cfg.state.n_states}, τ={cfg.state.temperature}, '
          f'hard={cfg.state.hard}, per_timestep={cfg.state.per_timestep}, '
          f'proj_dim={cfg.state.proj_dim}', flush=True)

    if cfg.data.dataset == 'seed':
        folds = [(2, 1, 0), (0, 2, 1), (1, 0, 2)]
        if args.max_folds is not None:
            folds = folds[:args.max_folds]
        test_accs = []
        for fold_idx, (train_sess, val_sess, test_sess) in enumerate(folds):
            print(f'\n=== Fold {fold_idx + 1}/{len(folds)} '
                  f'(train=session{train_sess}, val=session{val_sess}, test=session{test_sess}) ===',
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
            acc = run_single(cfg, device, train_loader, val_loader, test_loader)
            test_accs.append(acc)

        test_accs = torch.tensor(test_accs)
        print(f'\n=== 3-Fold Results ===', flush=True)
        print(f'Folds: {test_accs.tolist()}', flush=True)
        print(f'Mean: {test_accs.mean():.4f} \u00b1 {test_accs.std():.4f}', flush=True)
    else:
        all_subjects = list(range(1, 33))
        n_folds = 5 if args.max_folds is None else args.max_folds
        test_accs = []
        for fold in range(n_folds):
            test_subjects = [s for s in all_subjects if s % 5 == fold]
            remaining = [s for s in all_subjects if s % 5 != fold]
            val_subjects = [s for s in remaining if s % 5 == ((fold + 1) % 5)]
            train_subjects = [s for s in remaining if s % 5 not in [fold, (fold + 1) % 5]]
            print(f'\n=== Fold {fold + 1}/5 '
                  f'(train={len(train_subjects)}, val={len(val_subjects)}, test={len(test_subjects)}) ===',
                  flush=True)
            train_loader, val_loader, test_loader = deap_create_dataloaders(
                data_dir=cfg.data.data_dir,
                batch_size=cfg.training.batch_size,
                target=cfg.data.target,
                threshold=cfg.data.threshold,
                num_workers=cfg.data.num_workers,
                balanced=cfg.data.balanced,
                val_subjects=val_subjects,
                test_subjects=test_subjects,
            )
            print(f'Train: {len(train_loader.dataset)}, '
                  f'Val: {len(val_loader.dataset)}, '
                  f'Test: {len(test_loader.dataset)}', flush=True)
            acc = run_single(cfg, device, train_loader, val_loader, test_loader)
            test_accs.append(acc)

        test_accs = torch.tensor(test_accs)
        print(f'\n=== 5-Fold CV Results ===', flush=True)
        print(f'Folds: {test_accs.tolist()}', flush=True)
        print(f'Mean: {test_accs.mean():.4f} \u00b1 {test_accs.std():.4f}', flush=True)


if __name__ == '__main__':
    main()
