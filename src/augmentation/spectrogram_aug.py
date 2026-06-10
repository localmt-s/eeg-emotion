import torch
import numpy as np


def mixup(x, y, alpha=0.2):
    if alpha <= 0:
        return x, y, 1.0, y, y
    lam = np.random.beta(alpha, alpha)
    perm = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[perm]
    return mixed_x, perm, lam, y, y[perm]


def gaussian_noise(x, std=0.05):
    if std <= 0:
        return x
    noise = torch.randn_like(x) * x.std(dim=(1, 2), keepdim=True) * std
    return x + noise


def frequency_shift(spec, max_shift=2):
    B, C, F, T = spec.shape
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift == 0:
        return spec
    if shift > 0:
        shifted = torch.zeros_like(spec)
        shifted[:, :, shift:, :] = spec[:, :, :-shift, :]
    else:
        shifted = torch.zeros_like(spec)
        shifted[:, :, :shift, :] = spec[:, :, -shift:, :]
    return shifted


def time_masking(spec, mask_ratio=0.1):
    B, C, F, T = spec.shape
    if mask_ratio <= 0:
        return spec
    num_time_masks = np.random.randint(1, 4)
    for _ in range(num_time_masks):
        t_len = max(1, int(T * mask_ratio * np.random.uniform(0.5, 1.5)))
        t_start = np.random.randint(0, max(1, T - t_len))
        spec[:, :, :, t_start:t_start + t_len] = 0
    return spec
