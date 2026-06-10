import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from pathlib import Path


class CurriculumScheduler:
    def __init__(self, n_stages=5, epochs_per_stage=20, schedule_type='step'):
        self.n_stages = n_stages
        self.epochs_per_stage = epochs_per_stage
        self.schedule_type = schedule_type

    def get_stage(self, epoch):
        if self.schedule_type == 'step':
            stage = epoch // self.epochs_per_stage
            return min(stage, self.n_stages - 1)
        elif self.schedule_type == 'linear':
            progress = epoch / ((self.n_stages - 1) * self.epochs_per_stage)
            return min(int(progress * (self.n_stages - 1)), self.n_stages - 1)
        return 0

    def total_epochs(self):
        return self.n_stages * self.epochs_per_stage


def train_epoch(model, loader, criterion, optimizer, clamp_fn, stage, device,
                max_grad_norm=1.0, mixup_alpha=0.0, noise_std=0.0,
                freq_shift=0, time_mask_ratio=0.0):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        if noise_std > 0.0:
            noise = torch.randn_like(x) * x.std(dim=(1, 2), keepdim=True) * noise_std
            x = x + noise

        spec = clamp_fn(x, stage)

        if freq_shift > 0 or time_mask_ratio > 0:
            from src.augmentation.spectrogram_aug import frequency_shift, time_masking
            if freq_shift > 0:
                spec = frequency_shift(spec, freq_shift)
            if time_mask_ratio > 0:
                spec = time_masking(spec, time_mask_ratio)

        if mixup_alpha > 0.0:
            lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().to(device)
            perm = torch.randperm(x.size(0), device=device)
            spec = lam * spec + (1 - lam) * spec[perm]
            y_a, y_b = y, y[perm]
            optimizer.zero_grad()
            logits = model(spec)
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
        else:
            optimizer.zero_grad()
            logits = model(spec)
            loss = criterion(logits, y)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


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


def train_model(model, train_loader, val_loader, clamp_fn, scheduler,
                lr=1e-3, weight_decay=1e-4, device='cuda',
                log_interval=5, save_dir=None, mixup_alpha=0.0,
                label_smoothing=0.0, noise_std=0.0,
                freq_shift=0, time_mask_ratio=0.0):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_epochs = scheduler.total_epochs()
    history = {'train_acc': [], 'val_acc': [], 'stage': []}
    best_val_acc = 0.0
    stage_log = {}

    for epoch in range(1, total_epochs + 1):
        stage = scheduler.get_stage(epoch)

        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, clamp_fn, stage, device,
            mixup_alpha=mixup_alpha, noise_std=noise_std,
            freq_shift=freq_shift, time_mask_ratio=time_mask_ratio,
        )
        val_acc = evaluate(model, val_loader, clamp_fn, device, stage=None)

        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['stage'].append(stage)

        if epoch == 1 or stage not in stage_log:
            stage_log[stage] = {'epoch': epoch, 'val_acc': val_acc}

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if save_dir:
                Path(save_dir).mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), Path(save_dir) / 'best_model.pt')

        if epoch % log_interval == 0 or epoch == 1:
            print(
                f'Epoch {epoch:3d}/{total_epochs} | Stage {stage} | '
                f'Train Loss: {train_loss:.4f} | '
                f'Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}',
                flush=True,
            )

    print(f'\nTraining complete. Best val acc: {best_val_acc:.4f}', flush=True)
    print('Stage transition log:', flush=True)
    for s, info in stage_log.items():
        print(f'  Stage {s}: epoch {info["epoch"]}, val_acc={info["val_acc"]:.4f}', flush=True)

    if save_dir:
        torch.save(model.state_dict(), Path(save_dir) / 'final_model.pt')

    return history
