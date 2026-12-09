import torch
import torch.nn as nn
from torch import Tensor
from typing import Tuple
from .ERBEncoder import ERBEncoder
from .ERBDecoder import ERBDecoder

class DeepFilterNetDNN(nn.Module):
    def __init__(self, erb_bins: int = 32, channels: int = 64, hidden_size: int = 512, groups: int = 8, conv_lookahead: int = 2) -> None:
        super().__init__()
        
        self.encoder = ERBEncoder(
            erb_bins=erb_bins,
            channels=channels,
            hidden_size=hidden_size,
            groups=groups,
            conv_lookahead=conv_lookahead,
        )

        self.decoder = ERBDecoder(
            channels=channels,
            erb_bins=erb_bins,
            hidden_size=hidden_size
        )

    def forward(self, erb_features: Tensor) -> Tensor:
        # Stage 1:
        e0, e1, e2, e3, embedding = self.encoder(erb_features)
        gains = self.decoder(embedding, e0, e1, e2, e3)

        return gains
