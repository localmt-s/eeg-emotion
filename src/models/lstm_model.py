import torch.nn as nn


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        n_channels=32,
        n_freqs=65,
        d_model=128,
        n_layers=2,
        n_classes=2,
        dropout=0.3,
        bidirectional=False,
    ):
        super().__init__()
        self.input_dim = n_channels * n_freqs
        self.d_model = d_model

        self.input_proj = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, d_model),
        )
        self.lstm = nn.LSTM(
            d_model, d_model, n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=bidirectional,
        )
        lstm_out = d_model * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(lstm_out)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out, lstm_out // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_out // 2, n_classes),
        )

    def forward(self, x):
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * F)
        x = self.input_proj(x)
        x, _ = self.lstm(x)
        x = self.norm(x)
        x = x.mean(dim=1)
        return self.classifier(x)
