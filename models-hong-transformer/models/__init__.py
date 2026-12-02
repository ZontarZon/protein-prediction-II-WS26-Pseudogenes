"""Classifiers: a sequence encoder pools, meta features may join, a head scores."""

import torch
from torch import nn

import embed
import features

from .light_attention import LightAttention
from .transformer import Transformer

SEQUENCE = {"transformer": Transformer, "la": LightAttention}
NAMES = ("logreg", "mlp", *SEQUENCE)


class Net(nn.Module):
    def __init__(self, head, stem=None, encoder=None):
        super().__init__()
        self.head, self.stem, self.encoder = head, stem, encoder

    def forward(self, x, mask, extra):
        if self.encoder is not None:
            with torch.autocast("cuda", torch.bfloat16):
                x = self.encoder(self.stem(x) * mask.unsqueeze(-1), mask).float()
        if extra is not None:
            x = torch.cat([x, extra], -1)
        return self.head(x).squeeze(-1)


def mlp(dim, hidden=256, dropout=0.3):
    return nn.Sequential(
        nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
    )


def build(name, branch, vec_dim, extra_dim):
    """Model `name` for the vector input, or for the branch's per-residue input."""
    if name not in SEQUENCE:
        dim = vec_dim + extra_dim
        return Net(nn.Linear(dim, 1) if name == "logreg" else mlp(dim))
    if branch == "plm":
        stem = nn.Linear(embed.DIM, dim := 256)
    else:
        stem = nn.Embedding(features.TOKENS, dim := 128)
    encoder = SEQUENCE[name](dim)
    return Net(mlp(encoder.out_dim + extra_dim), stem, encoder)
