import scipy.io
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path


def binary_label(x, threshold=5.0):
    return (x > threshold).long()


DEAP_LABEL_NAMES = ['valence', 'arousal', 'dominance', 'liking']
N_EEG_CHANNELS = 32
N_TOTAL_CHANNELS = 40
N_TRIALS = 40
N_SAMPLES = 8064
SR = 128
BASELINE_SAMPLES = 384


class DEAPDataset(Dataset):
    def __init__(self, data_dir, subjects=None, target='arousal', threshold=5.0, remove_baseline=True, transform=None):
        data_dir = Path(data_dir)
        self.transform = transform

        all_data = []
        all_labels = []

        if subjects is None:
            subjects = list(range(1, 33))

        for subj in subjects:
            fpath = data_dir / f's{subj:02d}.mat'
            if not fpath.exists():
                fpath = data_dir / f'S{subj:02d}.mat'
            if not fpath.exists():
                continue

            mat = scipy.io.loadmat(fpath, squeeze_me=True)
            data = torch.tensor(mat['data'], dtype=torch.float32)
            labels = torch.tensor(mat['labels'], dtype=torch.float32)

            eeg = data[:, :N_EEG_CHANNELS, :]
            lab = labels[:, DEAP_LABEL_NAMES.index(target)]

            if remove_baseline:
                eeg = eeg[:, :, BASELINE_SAMPLES:]

            all_data.append(eeg)
            all_labels.append(binary_label(lab, threshold))

        self.data = torch.cat(all_data, dim=0)
        self.labels = torch.cat(all_labels, dim=0)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.labels[idx]
        if self.transform:
            x = self.transform(x)
        return x, y


class WindowedDEAPDataset(Dataset):
    def __init__(self, data_dir, subjects=None, target='arousal', threshold=5.0,
                 remove_baseline=True, window_size=512, stride=256, return_subject_id=False):
        data_dir = Path(data_dir)
        self.window_size = window_size
        self.stride = stride
        self.return_subject_id = return_subject_id

        if subjects is None:
            subjects = list(range(1, 33))

        all_windows = []
        all_labels = []
        all_subj_ids = []
        self.per_subj_data = {}

        for local_idx, subj in enumerate(subjects):
            fpath = data_dir / f's{subj:02d}.mat'
            if not fpath.exists():
                fpath = data_dir / f'S{subj:02d}.mat'
            if not fpath.exists():
                continue
            mat = scipy.io.loadmat(fpath, squeeze_me=True)
            data = torch.tensor(mat['data'], dtype=torch.float32)
            labels = torch.tensor(mat['labels'], dtype=torch.float32)
            eeg = data[:, :N_EEG_CHANNELS, :]
            lab = labels[:, DEAP_LABEL_NAMES.index(target)]
            if remove_baseline:
                eeg = eeg[:, :, BASELINE_SAMPLES:]
            self.per_subj_data[local_idx] = eeg
            n_trials, _, n_samples = eeg.shape
            for t in range(n_trials):
                trial_label = binary_label(lab[t], threshold)
                for start in range(0, n_samples - window_size + 1, stride):
                    all_windows.append((local_idx, t, start))
                    all_labels.append(trial_label)
                    all_subj_ids.append(local_idx)

        self.windows = all_windows
        self.labels = torch.tensor(all_labels)
        self.subj_ids = torch.tensor(all_subj_ids)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        local_idx, trial_idx, start = self.windows[idx]
        x = self.per_subj_data[local_idx][trial_idx, :, start:start + self.window_size]
        y = self.labels[idx]
        if self.return_subject_id:
            return x, y, self.subj_ids[idx]
        return x, y


def create_dataloaders(data_dir, batch_size=32, target='arousal', threshold=5.0,
                       val_subjects=None, test_subjects=None, num_workers=0,
                       balanced=False, windowed=False, window_size=512, stride=256):
    if val_subjects is None:
        val_subjects = list(range(25, 29))
    if test_subjects is None:
        test_subjects = list(range(29, 33))

    all_subjects = set(range(1, 33))
    train_subjects = sorted(all_subjects - set(val_subjects) - set(test_subjects))

    if windowed:
        train_set = WindowedDEAPDataset(data_dir, subjects=train_subjects, target=target,
                                        threshold=threshold, window_size=window_size, stride=stride)
    else:
        train_set = DEAPDataset(data_dir, subjects=train_subjects, target=target, threshold=threshold)
    val_set = DEAPDataset(data_dir, subjects=val_subjects, target=target, threshold=threshold)
    test_set = DEAPDataset(data_dir, subjects=test_subjects, target=target, threshold=threshold)

    def _loader(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, pin_memory=True)

    if balanced:
        labels = train_set.labels
        class_counts = labels.bincount()
        weight_per_class = 1.0 / class_counts.float()
        sample_weights = weight_per_class[labels]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        train_loader = DataLoader(train_set, batch_size=batch_size, sampler=sampler,
                                  num_workers=num_workers, pin_memory=True)
    else:
        train_loader = _loader(train_set, True)

    return (
        train_loader,
        _loader(val_set, False),
        _loader(test_set, False),
    )
