"""Compact neural models used in the experiments."""
import math

import torch
from torch import nn


class VanillaRNNForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(1, 24, batch_first=True)
        self.head = nn.Linear(24, 1)

    def forward(self, x):
        _, state = self.rnn(x)
        return self.head(state[-1]).squeeze(-1)


class LSTMForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(1, 24, batch_first=True)
        self.head = nn.Linear(24, 1)

    def forward(self, x):
        _, (hidden, _) = self.rnn(x)
        return self.head(hidden[-1]).squeeze(-1)


class CNNForecast(nn.Module):
    def __init__(self, window):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(16, 16, 3, padding=1), nn.ReLU())
        self.head = nn.Linear(16 * window, 1)

    def forward(self, x):
        return self.head(self.features(x.transpose(1, 2)).flatten(1)).squeeze(-1)


class TransformerForecast(nn.Module):
    def __init__(self, window):
        super().__init__()
        self.input = nn.Linear(1, 24)
        self.position = nn.Parameter(torch.zeros(1, window, 24))
        layer = nn.TransformerEncoderLayer(d_model=24, nhead=4, dim_feedforward=48,
                                           dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(24 * window, 1)

    def forward(self, x):
        encoded = self.encoder(self.input(x) * math.sqrt(24) + self.position)
        return self.head(encoded.flatten(1)).squeeze(-1)


class ImageCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(12, 12, 3, padding=1), nn.ReLU(),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(12, 2)

    def forward(self, x):
        return self.head(self.features(x))


class VanillaRNNOrder(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(1, 24, batch_first=True)
        self.head = nn.Linear(24, 2)

    def forward(self, x):
        _, state = self.rnn(x)
        return self.head(state[-1])


class LSTMOrder(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(1, 24, batch_first=True)
        self.head = nn.Linear(24, 2)

    def forward(self, x):
        _, (hidden, _) = self.rnn(x)
        return self.head(hidden[-1])


class TransformerOrder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(1, 24)
        self.position = nn.Parameter(torch.zeros(1, 32, 24))
        layer = nn.TransformerEncoderLayer(d_model=24, nhead=4, dim_feedforward=48,
                                           dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(24, 2)

    def forward(self, x):
        encoded = self.encoder(self.input(x) + self.position[:, :x.shape[1]])
        return self.head(encoded.mean(dim=1))
