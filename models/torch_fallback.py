import torch
import torch.nn as nn


class OneForecastFallback(nn.Module):
    """Small pure-PyTorch fallback for global inference when DGL is unavailable."""

    def __init__(self, params):
        super().__init__()
        in_ch = len(params.in_channels)
        out_ch = len(params.out_channels)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, out_ch, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


class NNGFallback(nn.Module):
    """Small pure-PyTorch fallback for regional refinement when DGL is unavailable."""

    def __init__(self, params):
        super().__init__()
        in_ch = len(params.in_channels2) + 2 * len(params.out_channels2)
        out_ch = len(params.out_channels2)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, out_ch, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)
