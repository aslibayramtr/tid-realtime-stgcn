"""V=46 eklem akisi uzerinde ST-GCN alternatifleri."""

from __future__ import annotations

import torch
from torch import nn

from src.graph.topology_46 import NUM_NODES, get_normalized_adjacency


def as_nctv(x: torch.Tensor) -> torch.Tensor:
    """(B, 4, 64, 46) veya (B, 4, 64, 46, 1) girdisini (B, C, T, V) yapar."""
    if x.ndim == 5 and x.shape[-1] == 1:
        x = x.squeeze(-1)
    if x.ndim != 4:
        raise ValueError(f"(B, C, T, V) bekleniyor, gelen={tuple(x.shape)}")
    return x


class SkeletonBiGRU_Attn(nn.Module):
    """Kare basi uzamsal kodlama, cift yonlu GRU ve zamansal cok basli dikkat."""

    def __init__(
        self,
        num_classes: int = 30,
        in_channels: int = 4,
        dropout: float = 0.3,
        num_nodes: int = NUM_NODES,
    ) -> None:
        super().__init__()
        spatial_dim = 128
        hidden = 64
        self.encoder = nn.Sequential(
            nn.Linear(in_channels * num_nodes, spatial_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(spatial_dim, spatial_dim),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=spatial_dim,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.0,
        )
        attn_dim = hidden * 2
        self.attn = nn.MultiheadAttention(
            embed_dim=attn_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(attn_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(attn_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = as_nctv(x)
        n, c, t, v = x.shape
        sequence = x.permute(0, 2, 1, 3).contiguous().view(n, t, c * v)
        sequence = self.encoder(sequence)
        sequence, _ = self.gru(sequence)
        attended, _ = self.attn(sequence, sequence, sequence, need_weights=False)
        sequence = self.norm(sequence + attended)
        pooled = sequence.mean(dim=1)
        return self.fc(self.dropout(pooled))


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, _, _ = x.shape
        weight = self.fc(self.pool(x).view(n, c)).view(n, c, 1, 1)
        return x * weight


class MultiScaleSTBlock(nn.Module):
    """A_hat uzamsal evrişim, k=3/5/9 paralel zaman ve kanal dikkati."""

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
        self.branches = nn.ModuleList(
            [
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    kernel_size=(kernel, 1),
                    padding=(kernel // 2, 0),
                    stride=(stride, 1),
                )
                for kernel in (3, 5, 9)
            ]
        )
        self.fuse = nn.Conv2d(out_channels * 3, out_channels, kernel_size=1)
        self.temporal_bn = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)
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
        branches = [branch(x) for branch in self.branches]
        x = self.fuse(torch.cat(branches, dim=1))
        x = self.dropout(self.temporal_bn(x))
        x = self.se(x)
        return self.relu(x + residual)


class MultiScale_STGCN(nn.Module):
    """Cok olcekli zamansal ST-GCN. Girdi (B, 4, T, 46) veya (B, 4, T, 46, 1)."""

    def __init__(self, num_classes: int = 30, in_channels: int = 4, dropout: float = 0.3) -> None:
        super().__init__()
        adjacency = torch.from_numpy(get_normalized_adjacency()).float()
        self.register_buffer("A_hat", adjacency)
        self.data_bn = nn.BatchNorm1d(in_channels * NUM_NODES)
        self.block1 = MultiScaleSTBlock(in_channels, 64, adjacency, stride=1, dropout=0.2)
        self.block2 = MultiScaleSTBlock(64, 64, adjacency, stride=2, dropout=0.2)
        self.block3 = MultiScaleSTBlock(64, 128, adjacency, stride=2, dropout=0.2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = as_nctv(x)
        n, c, t, v = x.shape
        x = x.permute(0, 1, 3, 2).contiguous().view(n, c * v, t)
        x = self.data_bn(x)
        x = x.view(n, c, v, t).permute(0, 1, 3, 2).contiguous()
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))
