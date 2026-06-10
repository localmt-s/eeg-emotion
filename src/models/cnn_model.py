import torch.nn as nn


class CNNClassifier(nn.Module):
    def __init__(
        self,
        n_channels=32,
        n_freqs=65,
        n_classes=2,
        dropout=0.3,
    ):
        super().__init__()
        self.temp_conv = nn.Sequential(
            nn.Conv2d(n_channels, n_channels * 2, kernel_size=(1, 15), padding=(0, 7), groups=n_channels),
            nn.Conv2d(n_channels * 2, n_channels * 2, kernel_size=(1, 1)),
            nn.BatchNorm2d(n_channels * 2),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout2d(dropout),
        )
        self.freq_conv = nn.Sequential(
            nn.Conv2d(n_channels * 2, n_channels * 4, kernel_size=(7, 1), padding=(3, 0)),
            nn.BatchNorm2d(n_channels * 4),
            nn.ELU(),
            nn.AvgPool2d((4, 1)),
            nn.Dropout2d(dropout),
        )
        self.temp_conv2 = nn.Sequential(
            nn.Conv2d(n_channels * 4, n_channels * 8, kernel_size=(1, 15), padding=(0, 7)),
            nn.BatchNorm2d(n_channels * 8),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 4)),
            nn.Dropout2d(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_channels * 8 * 4, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        x = self.temp_conv(x)
        x = self.freq_conv(x)
        x = self.temp_conv2(x)
        return self.classifier(x)
