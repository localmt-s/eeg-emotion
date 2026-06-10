import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import signal
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from src.utils.config import load_config
from src.data.dataset import DEAPDataset


FREQ_BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45),
}
BAND_NAMES = ['delta', 'theta', 'alpha', 'beta', 'gamma']


def extract_psd_features(trial, sr=128):
    n_channels = trial.shape[0]
    features = []
    for ch in range(n_channels):
        freqs, psd = signal.welch(trial[ch], fs=sr, nperseg=256)
        for band_name in BAND_NAMES:
            lo, hi = FREQ_BANDS[band_name]
            mask = (freqs >= lo) & (freqs <= hi)
            band_power = psd[mask].mean()
            features.append(band_power)
    return np.array(features)


def extract_all_features(dataset, sr=128):
    loader = dataset
    all_features = []
    all_labels = []
    for i in range(len(loader)):
        x, y = loader[i]
        feat = extract_psd_features(x.numpy(), sr)
        all_features.append(feat)
        all_labels.append(y.item())
    return np.array(all_features), np.array(all_labels)


def main(config_path='configs/experiment1.yaml'):
    cfg = load_config(config_path)

    train_ds = DEAPDataset(
        data_dir=cfg.data.data_dir,
        subjects=list(range(1, 25)),
        target=cfg.data.target,
        threshold=cfg.data.threshold,
        remove_baseline=cfg.data.remove_baseline,
    )
    val_ds = DEAPDataset(
        data_dir=cfg.data.data_dir,
        subjects=list(range(25, 29)),
        target=cfg.data.target,
        threshold=cfg.data.threshold,
        remove_baseline=cfg.data.remove_baseline,
    )
    test_ds = DEAPDataset(
        data_dir=cfg.data.data_dir,
        subjects=list(range(29, 33)),
        target=cfg.data.target,
        threshold=cfg.data.threshold,
        remove_baseline=cfg.data.remove_baseline,
    )

    print('Extracting PSD features...', flush=True)
    X_train, y_train = extract_all_features(train_ds, cfg.curriculum.sr)
    X_val, y_val = extract_all_features(val_ds, cfg.curriculum.sr)
    X_test, y_test = extract_all_features(test_ds, cfg.curriculum.sr)

    train_val_X = np.concatenate([X_train, X_val], axis=0)
    train_val_y = np.concatenate([y_train, y_val], axis=0)

    print(f'Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}', flush=True)

    models = {
        'SVM (RBF)': make_pipeline(StandardScaler(), SVC(kernel='rbf', gamma='scale')),
        'SVM (Linear)': make_pipeline(StandardScaler(), SVC(kernel='linear')),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    }

    print(f'\n{"Model":<20} {"Train Acc":<12} {"Val Acc":<12} {"Test Acc":<12}', flush=True)
    print('-' * 56, flush=True)
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        train_acc = clf.score(X_train, y_train)
        val_acc = clf.score(X_val, y_val)
        test_acc = clf.score(X_test, y_test)
        print(f'{name:<20} {train_acc:<12.4f} {val_acc:<12.4f} {test_acc:<12.4f}', flush=True)

        clf.fit(train_val_X, train_val_y)
        test_acc2 = clf.score(X_test, y_test)
        print(f'{"  + val retrain":<20} {"":<12} {"":<12} {test_acc2:<12.4f}', flush=True)
        print(flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/experiment1.yaml')
    args = parser.parse_args()
    main(args.config)
