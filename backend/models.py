"""
backend/models.py
=================

PyTorch model definition for V5 respiratory sound classifier.
Matching option_b_v5_best.pt state dict keys:
  - ConvBlock with BatchNorm2d
  - icbhi_head (4-class direct classification)
  - coswara_head (2-class classification)
"""

import torch
import torch.nn as nn


class ConvBlockBN(nn.Module):
    """
    ConvBlock matching V5 checkpoint state dict structure:
    block.0 = Conv2d, block.1 = BatchNorm2d
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        x = self.activation(x)
        return x


class AcousticBackboneBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlockBN(1, 16, stride=2),
            ConvBlockBN(16, 32, stride=2),
            ConvBlockBN(32, 64, stride=2),
            ConvBlockBN(64, 128, stride=2),
            ConvBlockBN(128, 192, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, start_dim=1)
        return x


class V5Model(nn.Module):
    """
    V5 Acoustic Model Architecture.
    
    Inputs: [B, 1, 128, 188]
    Outputs: [B, 4] ICBHI logits (normal, wheeze, crackle, wheeze_crackle)
    """

    def __init__(self):
        super().__init__()
        self.backbone = AcousticBackboneBN()
        self.embedding = nn.Sequential(
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
        )
        self.icbhi_head = nn.Linear(128, 4)
        self.coswara_head = nn.Linear(128, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        embed = self.embedding(features)
        return self.icbhi_head(embed)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.embedding(features)

    def get_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)
