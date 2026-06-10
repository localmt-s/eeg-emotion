import torch
import numpy as np
from pathlib import Path
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def extract_features(model, loader, clamp_fn, device, stage=None):
    model.eval()
    all_features = []
    all_labels = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            spec = clamp_fn(x, stage)
            B, C, F, T = spec.shape
            h = spec.permute(0, 3, 1, 2).reshape(B, T, C * F)
            h = model.input_proj(h)
            for block in model.mamba_blocks:
                h = block(h)
            h = model.norm(h)
            feats = h.mean(dim=1)
            all_features.append(feats.cpu())
            all_labels.append(y)
    return torch.cat(all_features).numpy(), torch.cat(all_labels).numpy()


def plot_tsne(features, labels, title, save_path, perplexity=30, random_state=42):
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state)
    emb = tsne.fit_transform(features)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#1f77b4', '#ff7f0e']
    for cls in [0, 1]:
        mask = labels == cls
        ax.scatter(emb[mask, 0], emb[mask, 1], c=colors[cls],
                   label=f'Class {cls} ({mask.sum()})', alpha=0.7, s=20)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {save_path}', flush=True)


def compare_stage_features(model, loader, clamp_fn, device, n_stages, save_dir='results/figures'):
    print('Extracting features at each curriculum stage...', flush=True)
    for stage in range(n_stages):
        feats, labels = extract_features(model, loader, clamp_fn, device, stage)
        plot_tsne(
            feats, labels,
            title=f'Curriculum Stage {stage}: {stage+1}/{n_stages}',
            save_path=Path(save_dir) / f'tsne_stage_{stage}.png',
        )
    feats, labels = extract_features(model, loader, clamp_fn, device, stage=None)
    plot_tsne(
        feats, labels,
        title='Full Spectrum (no masking)',
        save_path=Path(save_dir) / 'tsne_full_spec.png',
    )
