from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ElectrodeConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple[int, int], pool_time: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool_time = pool_time

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.elu(self.bn(self.conv(x)))
        if self.pool_time > 1:
            x = F.max_pool2d(x, kernel_size=(1, self.pool_time), stride=(1, self.pool_time))
        return x


class SelfOrganizedGraphConv(nn.Module):
    def __init__(self, in_features: int, hidden_features: int = 64, out_features: int = 32, top_k: int = 10):
        super().__init__()
        self.top_k = top_k
        self.embed = nn.Linear(in_features, hidden_features)
        self.proj = nn.Linear(in_features, out_features)
        self.out_norm = nn.LayerNorm(out_features)

    def forward(self, node_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embed = torch.tanh(self.embed(node_features))
        scores = torch.matmul(embed, embed.transpose(1, 2))
        adj = torch.softmax(scores, dim=-1)
        if self.top_k and self.top_k < adj.size(-1):
            values, indices = torch.topk(adj, k=self.top_k, dim=-1)
            sparse_adj = torch.zeros_like(adj).scatter_(-1, indices, values)
            adj = sparse_adj / sparse_adj.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        aggregated = torch.matmul(adj, node_features)
        out = self.proj(aggregated)
        return F.elu(self.out_norm(out)), adj


class SOGNN(nn.Module):
    """SOGNN-style model for inputs shaped (batch, 62, 5, 64)."""

    def __init__(
        self,
        num_electrodes: int = 62,
        num_classes: int = 4,
        top_k: int = 10,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_electrodes = num_electrodes
        self.block1 = ElectrodeConvBlock(1, 32, kernel_size=(5, 5), pool_time=2)
        self.block2 = ElectrodeConvBlock(32, 64, kernel_size=(1, 5), pool_time=2)
        self.block3 = ElectrodeConvBlock(64, 128, kernel_size=(1, 5), pool_time=2)

        self.graph1 = SelfOrganizedGraphConv(32 * 30, top_k=top_k)
        self.graph2 = SelfOrganizedGraphConv(64 * 13, top_k=top_k)
        self.graph3 = SelfOrganizedGraphConv(128 * 4, top_k=top_k)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_electrodes * 32 * 3, num_classes)

    def _flatten_per_electrode(self, x: torch.Tensor) -> torch.Tensor:
        batch_nodes = x.size(0)
        x = x.flatten(start_dim=1)
        return x.view(-1, self.num_electrodes, x.size(-1))

    def forward(self, x: torch.Tensor, return_adjacency: bool = False):
        batch = x.size(0)
        x = x.reshape(batch * self.num_electrodes, 1, x.size(2), x.size(3))

        h1 = self.block1(x)
        g1, a1 = self.graph1(self._flatten_per_electrode(h1))

        h2 = self.block2(h1)
        g2, a2 = self.graph2(self._flatten_per_electrode(h2))

        h3 = self.block3(h2)
        g3, a3 = self.graph3(self._flatten_per_electrode(h3))

        features = torch.cat([g1, g2, g3], dim=-1).flatten(start_dim=1)
        logits = self.classifier(self.dropout(features))
        if return_adjacency:
            return logits, (a1, a2, a3)
        return logits
