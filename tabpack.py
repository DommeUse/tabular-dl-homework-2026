"""PLE Embeddings and their TabPack integration."""

import math
import torch
from tabpackage.nn import BufferPack, NumericalFeatureEmbeddingsPack, ParameterPack


def piecewise_linear_encoding(x, w, b, single_bin_mask):
    """[..., B, F] -> [..., B, F, T]. Keep extrapolating tails (both for a single bin)."""
    embeds = x.unsqueeze(-1) * w.unsqueeze(-3) + b.unsqueeze(-3)

    if embeds.shape[-1] == 1:
        return embeds
    left = embeds[..., 0].clamp_max(1)
    middle = embeds[..., 1:-1].clamp(0, 1)
    right = embeds[..., -1]
    right = torch.where(single_bin_mask.unsqueeze(-2), right, right.clamp_min(0))

    return torch.concat((left.unsqueeze(-1), middle, right.unsqueeze(-1)), dim = -1)


def encoding_coefficients(bin_edges, max_bins):
    """Prepare fixed interval coefficients from one 1-D edge tensor per feature.

    Return w and b of shape (n_features, max_bins) and a boolean
    single-bin mask of shape (n_features,). Store the last interval at -1.
    """

    F = len(bin_edges)
    w = [1.0 / (bin_edges[i][1:] - bin_edges[i][:-1]) for i in range(F)]
    b = [-bin_edges[i][:-1] * w[i] for i in range(F)]

    single_bin_mask = torch.tensor([len(bin_edges[i]) == 2 for i in range(F)], dtype = torch.bool)
    w = torch.stack([
        torch.concat((weights[:-1], torch.zeros(max_bins - len(weights)), weights[-1:]))
        for weights in w
    ])
    b = torch.stack([
        torch.concat((bias[:-1], torch.zeros(max_bins - len(bias)), bias[-1:]))
        for bias in b
    ])

    return w, b, single_bin_mask


class PiecewiseLinearEmbeddingsPack(NumericalFeatureEmbeddingsPack):
    def __init__(
        self,
        n_features,
        d_embedding,
        *,
        max_d_embedding=None,
        pack_size,
        bin_edges,
        max_bins,
    ):
        super().__init__(pack_size=pack_size)
        if isinstance(d_embedding, int):
            if max_d_embedding is not None and max_d_embedding != d_embedding:
                raise ValueError("max_d_embedding must equal a shared embedding width")
            d_embedding = [d_embedding] * pack_size
        if max_d_embedding is None:
            max_d_embedding = max(d_embedding)
        if len(d_embedding) != pack_size or not all(
            0 < d <= max_d_embedding for d in d_embedding
        ):
            raise ValueError(
                "Expected one positive embedding width per member within max_d_embedding"
            )

        # For each model, compute coefficients from its list bin_edges
        # Stack w, b and single_bin_mask in model order and register as BufferPack.
        # Initialize linear_weight, linear_bias, encoding_weight (ParameterPack)
        # and output_mask (BufferPack). Shapes and initialization: README, part 2.

        self.models_coefficients = [encoding_coefficients(bin_edges[k], max_bins) for k in range(pack_size)]
        self.w = BufferPack(torch.stack([self.models_coefficients[k][0] for k in range(pack_size)]))
        self.b = BufferPack(torch.stack([self.models_coefficients[k][1] for k in range(pack_size)]))
        self.single_bin_mask = BufferPack(torch.stack([self.models_coefficients[k][2] for k in range(pack_size)]))

        linear_weight = torch.zeros(pack_size, n_features, max_d_embedding)
        linear_bias = torch.zeros(pack_size, n_features, max_d_embedding)

        for k in range(pack_size):
            linear_weight[k, ...].uniform_(-1 / math.sqrt(d_embedding[k]), 1 / math.sqrt(d_embedding[k]))
            linear_bias[k, ...].uniform_(-1 / math.sqrt(d_embedding[k]), 1 / math.sqrt(d_embedding[k]))

        self.linear_weight = ParameterPack(linear_weight)
        self.linear_bias = ParameterPack(linear_bias)

        self.encoding_weight = ParameterPack(torch.zeros(pack_size, n_features, max_bins, max_d_embedding))

        self.output_mask = BufferPack(torch.tensor(d_embedding).unsqueeze(-1) > torch.arange(max_d_embedding).unsqueeze(0))



    @property
    def pack_size(self):
        return self.linear_bias.shape[0]

    def get_output_shape(self) -> torch.Size:
        """Shape of one object: (n_features, max_d_embedding)."""
        return torch.Size(self.linear_bias.shape[1:])

    def forward(self, x, pack_idx=None):
        # Add the raw-value embedding and the encoding correction, then mask output channels.
        if pack_idx is None:
            pack_idx = torch.arange(self.pack_size)

        linear_part = x.unsqueeze(-1) * self.linear_weight[pack_idx].unsqueeze(1) + self.linear_bias[pack_idx].unsqueeze(1)
        encoding_part = piecewise_linear_encoding(x, self.w[pack_idx], self.b[pack_idx], self.single_bin_mask[pack_idx])
        encoding_part = (encoding_part.unsqueeze(-2) @ self.encoding_weight[pack_idx].unsqueeze(1)).squeeze(-2)
        return (linear_part + encoding_part) * self.output_mask[pack_idx].unsqueeze(1).unsqueeze(2)
