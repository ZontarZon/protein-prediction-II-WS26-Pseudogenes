import torch
from torch import nn


class LightAttention(nn.Module):
    """Light Attention (Stärk et al. 2021): attention-weighted sum and max pooling."""

    def __init__(self, dim, kernel=9, dropout=0.25):
        super().__init__()
        self.values = nn.Conv1d(dim, dim, kernel, padding=kernel // 2)
        self.scores = nn.Conv1d(dim, dim, kernel, padding=kernel // 2)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = 2 * dim

    def forward(self, x, mask):
        x, pad = x.transpose(1, 2), ~mask.unsqueeze(1)
        values = self.dropout(self.values(x))
        attention = self.scores(x).masked_fill(pad, float("-inf")).softmax(-1)
        pooled = (values * attention).sum(-1)
        return torch.cat([pooled, values.masked_fill(pad, float("-inf")).amax(-1)], -1)
