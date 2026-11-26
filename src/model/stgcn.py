"""Hafif tek akisli ST-GCN (V=46, C=4)."""

from __future__ import annotations

import torch
from torch import nn

from src.graph.topology_46 import NUM_NODES, get_normalized_adjacency


class SpatialTemporalBlock(nn.Module):
    """Uzamsal komşuluk carpimi, 1x1 kanal karisimi ve zamansal konvolusyon."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A_hat: torch.Tensor,
        stride: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.register_buffer("A_hat", A_hat.detach().float().clone())
        self.spatial = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.spatial_bn = nn.BatchNorm2d(out_channels)
        self.temporal = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=(9, 1),
            padding=(4, 0),
            stride=(stride, 1),
        )
        self.temporal_bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        x = torch.einsum("nctv,vw->nctw", x, self.A_hat)
        x = self.relu(self.spatial_bn(self.spatial(x)))
        x = self.dropout(self.temporal_bn(self.temporal(x)))
        return self.relu(x + residual)


class STGCN_V46(nn.Module):
    """
    Girdi: (N, 4, T, 46)
    Bloklar: 4->64, 64->64 (stride 2), 64->128 (stride 2)
    """

    def __init__(self, num_classes: int = 30, in_channels: int = 4, dropout: float = 0.3) -> None:
        super().__init__()
        adjacency = torch.from_numpy(get_normalized_adjacency()).float()
        self.register_buffer("A_hat", adjacency)
        self.data_bn = nn.BatchNorm1d(in_channels * NUM_NODES)
        self.block1 = SpatialTemporalBlock(in_channels, 64, adjacency, stride=1, dropout=0.2)
        self.block2 = SpatialTemporalBlock(64, 64, adjacency, stride=2, dropout=0.2)
        self.block3 = SpatialTemporalBlock(64, 128, adjacency, stride=2, dropout=0.2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t, v = x.shape
        x = x.permute(0, 1, 3, 2).contiguous().view(n, c * v, t)
        x = self.data_bn(x)
        x = x.view(n, c, v, t).permute(0, 1, 3, 2).contiguous()
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)
