import torch
from torch import nn


class Transformer(nn.Module):
    """Learned positions, pre-norm encoder layers, masked mean pooling."""

    def __init__(self, dim, layers=2, heads=4, max_len=1024, dropout=0.1):
        super().__init__()
        self.position = nn.Parameter(torch.randn(max_len, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout, "gelu", batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.out_dim = dim

    def forward(self, x, mask):
        x = self.layers(x + self.position[: x.shape[1]], src_key_padding_mask=~mask)
        weight = mask.unsqueeze(-1).to(x.dtype)
        return (self.norm(x) * weight).sum(1) / weight.sum(1)
