"""Neural networks used for image classification and concrete regression."""

import torch
from torch import nn


def make_regressor(n_features, size):
    if size == "small":
        # Without a nonlinear activation, this network learns a linear curve.
        return nn.Sequential(nn.Linear(n_features, 2), nn.Linear(2, 1))

    widths = (32, 32) if size == "medium" else (256, 256, 256)
    layers = []
    for width in widths:
        layers.extend([nn.Linear(n_features, width), nn.ReLU()])
        n_features = width
    return nn.Sequential(*layers, nn.Linear(n_features, 1))


class CNN(nn.Module):
    def __init__(self, base_channels, blocks):
        super().__init__()
        layers = []
        incoming = 1
        for block in range(blocks):
            outgoing = base_channels * 2**block
            layers.extend([nn.Conv2d(incoming, outgoing, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
            incoming = outgoing
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(incoming, 10)

    def forward(self, x):
        features = self.features(x)
        return self.head(features.mean(dim=(2, 3)))


def make_cnn(checkpoint):
    channels, blocks = (8, 1) if checkpoint == "underfit" else (64, 3)
    return CNN(channels, blocks).to(memory_format=torch.channels_last)
