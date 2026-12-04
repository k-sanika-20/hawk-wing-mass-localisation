"""Graph attention network (GAT) over the wing's sensors.

How it works, step by step:
1. Encoder: a small linear layer turns each sensor's FRF curve
   (256 numbers) into a 32-number summary.
2. Graph attention, twice: every sensor looks at its nearby sensors and
   decides how much to listen to each one (the attention weights), then
   mixes in their summaries. The weights depend on the data, so the model
   can learn which neighbours matter.
3. Pooling: average and max over all sensors give one vector for the run.
4. Classifier: a linear layer turns that vector into class scores.

Every layer is created in __init__, so the optimizer trains all of them.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttention(nn.Module):
    """One multi-head graph attention layer (GATv2 scoring).

    For sensor i and neighbour j:
        score_ij  = a . LeakyReLU(W_dst h_i + W_src h_j)
        weight_ij = softmax over j of score_ij        (only over neighbours)
        new h_i   = h_i + sum_j weight_ij * W_val h_j
    """

    def __init__(self, dim: int, heads: int, mask: np.ndarray, dropout: float):
        super().__init__()
        assert dim % heads == 0, "hidden size must be divisible by heads"
        n = len(mask)
        self.h, self.d = heads, dim // heads
        self.w_src = nn.Linear(dim, dim, bias=False)
        self.w_dst = nn.Linear(dim, dim, bias=False)
        self.w_val = nn.Linear(dim, dim, bias=False)
        self.att = nn.Parameter(torch.randn(heads, self.d) * 0.1)
        self.register_buffer("mask", torch.as_tensor(mask | np.eye(n, dtype=bool)))
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = h.shape
        src = self.w_src(h).view(b, n, self.h, self.d)
        dst = self.w_dst(h).view(b, n, self.h, self.d)
        val = self.w_val(h).view(b, n, self.h, self.d)
        score = (F.leaky_relu(dst[:, :, None] + src[:, None, :], 0.2) * self.att).sum(-1)  # (b, i, j, head)
        score = score.masked_fill(~self.mask[None, :, :, None], float("-inf"))
        weight = torch.softmax(score, dim=2)
        msg = torch.einsum("bijh,bjhd->bihd", self.drop(weight), val).reshape(b, n, -1)
        return self.norm(h + F.elu(msg)), weight.mean(-1)


class SensorGAT(nn.Module):
    def __init__(self, n_inputs: int, mask: np.ndarray, n_classes: int,
                 hidden: int = 32, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_inputs, hidden), nn.ELU(), nn.Dropout(dropout))
        self.gat1 = GraphAttention(hidden, heads, mask, dropout)
        self.gat2 = GraphAttention(hidden, heads, mask, dropout)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x: torch.Tensor) -> dict:
        h = self.encoder(x)                      # (runs, sensors, hidden)
        h, _ = self.gat1(h)
        h, attention = self.gat2(h)
        pooled = torch.cat([h.mean(1), h.amax(1)], dim=-1)
        return {"logits": self.classifier(pooled), "attention": attention}
