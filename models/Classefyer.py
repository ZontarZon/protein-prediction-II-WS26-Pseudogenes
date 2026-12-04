from torch import nn


class Classefyer(nn.Sequential):
    """Map a batch of embeddings to regular and pseudogene logits."""

    def __init__(self, embedding_dim, hidden_sizes):
        layers = []
        input_size = embedding_dim
        for hidden_size in hidden_sizes:
            layers.extend((nn.Linear(input_size, hidden_size), nn.ReLU()))
            input_size = hidden_size
        layers.append(nn.Linear(input_size, 2))
        super().__init__(*layers)


class GELUClassefyer(nn.Module):
    """Map a batch of embeddings to two logits using a deeper MLP."""

    def __init__(self, embedding_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 2),
            nn.Softmax()
        )

    def forward(self, embeddings):
        return self.layers(embeddings)
