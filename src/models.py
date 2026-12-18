"""One five-session log-variance forecast per industry window."""

from torch import nn


class LSTMRegressor(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.lstm = nn.LSTM(channels, hidden_size=16, batch_first=True)
        self.head = nn.Linear(16, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.head(sequence[:, -1]).squeeze(-1)


class CNNRegressor(nn.Module):
    def __init__(self, channels):
        super().__init__()
        layers = []
        for dilation in (1, 2, 4):
            layers.append(nn.Conv1d(channels, 11, kernel_size=5, dilation=dilation,
                                    padding=2 * dilation))
            layers.append(nn.ReLU())
            channels = 11
        self.filters = nn.Sequential(*layers)
        self.head = nn.Linear(11, 1)

    def forward(self, x):
        # The whole input window is observed. Pool only within that window.
        features = self.filters(x.transpose(1, 2))
        return self.head(features.mean(dim=-1)).squeeze(-1)
