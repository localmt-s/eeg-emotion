import re
import scipy.io
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

PAD_TO = 53001
LABEL_MAP = {-1: 0, 0: 1, 1: 2}
SEED_LABELS = torch.tensor([1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 0, 1, -1])


class SEEDDataset(Dataset):
    def __init__(self, data_dir, subjects=None, sessions=None):
        data_dir = Path(data_dir)
        if subjects is None:
            subjects = list(range(1, 16))
        self.mapped_labels = torch.tensor([LABEL_MAP[l.item()] for l in SEED_LABELS])

        all_data = []
        all_labels = []

        for subj in subjects:
            subj_files = sorted(data_dir.glob(f'{subj}_*.mat'))
            if sessions is not None:
                subj_files = [subj_files[i] for i in sessions if i < len(subj_files)]
            for fpath in subj_files:
                mat = scipy.io.loadmat(fpath)
                var_names = sorted([k for k in mat.keys() if not k.startswith('__')])
                trial_keys = [k for k in var_names if 'eeg' in k.lower()]
                trial_keys = sorted(
                    trial_keys,
                    key=lambda k: int(re.search(r'eeg(\d+)', k, re.IGNORECASE).group(1)),
                )
                for i, key in enumerate(trial_keys):
                    trial = torch.tensor(mat[key], dtype=torch.float32)
                    if trial.shape[1] < PAD_TO:
                        trial = F.pad(trial, (0, PAD_TO - trial.shape[1]))
                    elif trial.shape[1] > PAD_TO:
                        trial = trial[:, :PAD_TO]
                    all_data.append(trial)
                    all_labels.append(self.mapped_labels[i])

        self.data = torch.stack(all_data, dim=0)
        self.labels = torch.tensor(all_labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def seed_create_dataloaders(data_dir, train_sessions, val_sessions, test_sessions,
                            batch_size=32, num_workers=0):
    subjects = list(range(1, 16))
    train_set = SEEDDataset(data_dir, subjects=subjects, sessions=train_sessions)
    val_set = SEEDDataset(data_dir, subjects=subjects, sessions=val_sessions)
    test_set = SEEDDataset(data_dir, subjects=subjects, sessions=test_sessions)

    def _loader(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, pin_memory=True)

    return (
        _loader(train_set, True),
        _loader(val_set, False),
        _loader(test_set, False),
    )
