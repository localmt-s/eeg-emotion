import torch
import torch.nn as nn


class VGGBlock(nn.Module):
    def __init__(self, in_c, out_c, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class EEGSpecCNN(nn.Module):
    def __init__(self, n_channels=62, n_freqs=129, n_classes=3, dropout=0.5):
        super().__init__()

        self.features = nn.Sequential(
            VGGBlock(n_channels, 64),
            VGGBlock(64, 128),
            VGGBlock(128, 256),
            VGGBlock(256, 256, pool=False),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
