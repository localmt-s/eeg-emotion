import torch
import torch.nn.functional as F


FREQ_BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45),
}

BAND_ORDER = ['gamma', 'beta', 'alpha', 'theta', 'delta']
BAND_ORDER_LOW_TO_HIGH = ['delta', 'theta', 'alpha', 'beta', 'gamma']


def freq_to_bins(f_low, f_high, n_fft, sr):
    low = int(torch.floor(torch.tensor(f_low / sr * n_fft)).item())
    high = int(torch.ceil(torch.tensor(f_high / sr * n_fft)).item())
    return low, high


class SpectralClamping:
    def __init__(self, mode='band', band_order='high_to_low', sr=128, n_fft=128, hop_length=64, n_stages=5):
        self.mode = mode
        self.band_order = band_order
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_stages = n_stages
        if band_order == 'low_to_high':
            self.order = BAND_ORDER_LOW_TO_HIGH
        else:
            self.order = BAND_ORDER

    def _stft(self, x):
        B, C, T = x.shape
        x_flat = x.reshape(B * C, T)
        spec = torch.stft(
            x_flat, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=torch.hann_window(self.n_fft, device=x.device),
            return_complex=True, center=True, pad_mode='reflect',
        )
        _, F, T_frames = spec.shape
        return spec.abs().reshape(B, C, F, T_frames)

    def _band_mask(self, stage, device, F):
        mask = torch.zeros(F, device=device)
        if self.band_order == 'expanded_first':
            n_bands = min(stage + 2, len(self.order))
        else:
            n_bands = stage + 1
        bands_to_include = self.order[:n_bands]
        for band_name in bands_to_include:
            f_low, f_high = FREQ_BANDS[band_name]
            lo, hi = freq_to_bins(f_low, f_high, self.n_fft, self.sr)
            hi = min(hi, F)
            lo = min(lo, F - 1)
            mask[lo:hi] = 1.0
        if stage >= self.n_stages - 1:
            mask[:] = 1.0
        return mask

    def _energy_mask(self, x_spec, stage):
        B, C, F, T = x_spec.shape
        energy = x_spec ** 2
        flat = energy.reshape(B, C, -1)
        thresholds = flat.kthvalue(
            k=max(1, int((1.0 - (stage + 1) / self.n_stages) * flat.shape[-1])),
            dim=-1,
        ).values.unsqueeze(-1)
        mask = (flat >= thresholds).float()
        mask = mask.reshape(B, C, F, T)
        if stage >= self.n_stages - 1:
            mask = torch.ones_like(mask)
        return mask

    def _clamp_mask(self, x_spec, stage, band_mode):
        if band_mode:
            mask = self._band_mask(stage, x_spec.device, x_spec.shape[2])
            return x_spec * mask[None, None, :, None]
        else:
            energy_mask = self._energy_mask(x_spec, stage)
            return x_spec * energy_mask

    def forward(self, x, stage):
        if stage is None or stage >= self.n_stages - 1:
            return self._stft(x)
        spec = self._stft(x)
        band_mode = self.mode == 'band'
        return self._clamp_mask(spec, stage, band_mode)

    def __call__(self, x, stage=None):
        return self.forward(x, stage)


class FeatureMasking:
    def __init__(self, feature_type='de', sr=128, n_fft=128, hop_length=64, n_stages=5):
        self.feature_type = feature_type
        self.n_stages = n_stages
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        if feature_type == 'de':
            from .de_features import DEFeatures
            self.de = DEFeatures(sr, n_fft, hop_length)
        else:
            self.de = None

    def __call__(self, x, stage=None):
        if self.feature_type == 'stft':
            return SpectralClamping(
                mode='band', sr=self.sr, n_fft=self.n_fft,
                hop_length=self.hop_length, n_stages=self.n_stages,
            )(x, stage)
        de = self.de(x)
        if stage is None or stage >= self.n_stages - 1:
            return de
        mask = torch.zeros(5, device=de.device, dtype=de.dtype)
        mask[:stage + 1] = 1.0
        return de * mask[None, None, :, None]
