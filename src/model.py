"""A small convolutional network."""

import torch.nn as nn


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),  # find patterns
        nn.ReLU(),  # keep positive responses (adds non-linearity)
        nn.MaxPool2d(2),  # halve height and width
    )


class SmallCNN(nn.Module):
    def __init__(self, n_classes=10, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
