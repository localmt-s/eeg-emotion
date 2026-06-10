import torch
import numpy as np

FREQ_BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45),
}

WEAK_BANDS = ['delta', 'theta']


def freq_to_bins(f_low, f_high, n_fft, sr):
    lo = int(np.floor(f_low / sr * n_fft))
    hi = int(np.ceil(f_high / sr * n_fft))
    return lo, hi


class CombinedMasking:
    def __init__(self, n_fft=128, sr=128, energy_ratio=0.25,
                 weak_band_prob=0.5, random_block_ratio=0.15):
        self.n_fft = n_fft
        self.sr = sr
        self.energy_ratio = energy_ratio
        self.weak_band_prob = weak_band_prob
        self.random_block_ratio = random_block_ratio

    def _energy_mask_1d(self, spec):
        B, C, F, T = spec.shape
        energy = spec.pow(2).mean(dim=(1, 3))
        k = max(1, int(self.energy_ratio * F))
        threshold = energy.kthvalue(k, dim=-1).values
        return (energy >= threshold.unsqueeze(-1))

    def _weak_band_mask_1d(self, device, F):
        mask = torch.ones(F, device=device)
        if torch.rand(1).item() < self.weak_band_prob:
            for band_name in WEAK_BANDS:
                f_low, f_high = FREQ_BANDS[band_name]
                lo, hi = freq_to_bins(f_low, f_high, self.n_fft, self.sr)
                hi = min(hi, F)
                lo = min(lo, F - 1)
                mask[lo:hi] = 0.0
        return mask

    def _random_block_mask_1d(self, device, F):
        mask = torch.ones(F, device=device)
        num_to_mask = int(self.random_block_ratio * F)
        if num_to_mask < 1:
            return mask
        masked = 0
        while masked < num_to_mask:
            block_size = np.random.randint(3, min(9, F))
            start = np.random.randint(0, max(1, F - block_size))
            end = min(start + block_size, F)
            mask[start:end] = 0.0
            masked += (end - start)
        return mask

    def __call__(self, spec):
        B, C, F, T = spec.shape
        device = spec.device

        energy_mask_2d = self._energy_mask_1d(spec)
        weak_mask_1d = self._weak_band_mask_1d(device, F)
        block_mask_1d = self._random_block_mask_1d(device, F)

        final_mask = energy_mask_2d.unsqueeze(1).unsqueeze(-1).float()
        final_mask = final_mask * weak_mask_1d.unsqueeze(0).unsqueeze(1).unsqueeze(-1)
        final_mask = final_mask * block_mask_1d.unsqueeze(0).unsqueeze(1).unsqueeze(-1)

        masked_spec = spec * final_mask
        mask_1d = final_mask[:, 0, :, 0]
        return masked_spec, mask_1d
