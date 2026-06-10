import torch
import torch.nn as nn
import torch.nn.functional as F

FREQ_BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45),
}

BAND_ORDER = ['gamma', 'beta', 'alpha', 'theta', 'delta']


def freq_to_bins(f_low, f_high, n_fft, sr):
    low = int(torch.floor(torch.tensor(f_low / sr * n_fft)).item())
    high = int(torch.ceil(torch.tensor(f_high / sr * n_fft)).item())
    return low, high


class DEFeatures(nn.Module):
    def __init__(self, sr=128, n_fft=128, hop_length=64, eps=1e-6):
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.eps = eps

        band_bins = []
        n_freqs = n_fft // 2 + 1
        for band_name in BAND_ORDER:
            f_low, f_high = FREQ_BANDS[band_name]
            lo, hi = freq_to_bins(f_low, f_high, n_fft, sr)
            hi = min(hi, n_freqs)
            band_bins.append((lo, hi))
        self.band_bins = band_bins

    def forward(self, x):
        B, C, T = x.shape
        x_flat = x.reshape(B * C, T)
        spec = torch.stft(
            x_flat, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=torch.hann_window(self.n_fft, device=x.device),
            return_complex=True, center=True, pad_mode='reflect',
        )
        mag = spec.abs()
        n_freqs = self.n_fft // 2 + 1
        _, _, T_frames = mag.shape
        mag = mag.reshape(B, C, n_freqs, T_frames)

        de_list = []
        for lo, hi in self.band_bins:
            power = mag[:, :, lo:hi, :].mean(dim=2)
            de = 0.5 * torch.log(2 * torch.pi * torch.e * power + self.eps)
            de_list.append(de)

        return torch.stack(de_list, dim=2)
