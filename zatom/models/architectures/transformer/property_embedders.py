"""Embedders for multi-property conditioning.

Each property (band gap, energy above hull, chemical system, ...) gets its own embedder. A null
input embeds to exactly zero, so an unset property adds nothing to the model: this is what makes
every property independently optional and gives classifier-free guidance its unconditional pass.

- Scalars: NaN = null. Optionally standardised as (x - shift) / scale before the MLP.
- Element sets: a multi-hot vector over atomic numbers (index = Z); all-zero = null.
"""

import torch
import torch.nn as nn
from torch import Tensor


class _PropertyEmbedder(nn.Module):
    """Shared null masking and CFG dropout. Subclasses define `mlp`, `is_null` and `_features`."""

    def __init__(self, in_features: int, hidden_size: int, dropout_prob: float):
        super().__init__()
        self.dropout_prob = dropout_prob
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.SiLU(inplace=False),
            nn.Linear(hidden_size, hidden_size),
        )

    def is_null(self, x: Tensor) -> Tensor:  # (B,) bool
        """Return which samples carry no value for this property."""
        raise NotImplementedError

    def _features(self, x: Tensor) -> Tensor:  # (B, in_features)
        raise NotImplementedError

    def forward(
        self,
        x: Tensor,
        train: bool,
        force_uncond: bool = False,
        drop_mask: Tensor | None = None,
    ) -> Tensor:  # (B, hidden_size)
        """Embed property values.

        Args:
            x: Per-sample values: (B,) for scalars, (B, num_elements) for element sets.
            train: Whether the model is training (enables random CFG dropout).
            force_uncond: Return zeros regardless of input.
            drop_mask: Optional (B,) bool of extra samples to null (OR-ed with random dropout).

        Returns:
            Embeddings of shape (B, hidden_size); exactly zero for null or dropped samples.
        """
        emb = self.mlp(self._features(x))
        if force_uncond:
            return torch.zeros_like(emb)
        keep = ~self.is_null(x)
        if train and self.dropout_prob > 0:
            keep = keep & (torch.rand(keep.shape[0], device=emb.device) >= self.dropout_prob)
        if drop_mask is not None:
            keep = keep & ~drop_mask.to(device=emb.device, dtype=torch.bool)
        return emb * keep.unsqueeze(-1).to(emb.dtype)


class ScalarPropertyEmbedder(_PropertyEmbedder):
    """Embeds a scalar property; NaN = null.

    Args:
        hidden_size: Output embedding dimension (= model hidden size).
        dropout_prob: Probability of nulling a sample during training (CFG).
        shift: Subtracted before embedding.
        scale: Divides after the shift.
    """

    def __init__(
        self, hidden_size: int, dropout_prob: float = 0.1, shift: float = 0.0, scale: float = 1.0
    ):
        super().__init__(1, hidden_size, dropout_prob)
        self.shift = float(shift)
        self.scale = float(scale)

    def is_null(self, x: Tensor) -> Tensor:
        return torch.isnan(x)

    def _features(self, x: Tensor) -> Tensor:
        x = (x.float().nan_to_num(self.shift) - self.shift) / self.scale
        return x.unsqueeze(-1)


class ElementSetEmbedder(_PropertyEmbedder):
    """Embeds a set of elements given as a multi-hot vector over atomic numbers; all-zero = null.

    Args:
        hidden_size: Output embedding dimension (= model hidden size).
        num_elements: Multi-hot width (the model's element vocabulary, index = Z).
        dropout_prob: Probability of nulling a sample during training (CFG).
    """

    def __init__(self, hidden_size: int, num_elements: int = 100, dropout_prob: float = 0.1):
        super().__init__(num_elements, hidden_size, dropout_prob)
        self.num_elements = num_elements

    def is_null(self, x: Tensor) -> Tensor:
        return ~(x > 0).any(dim=-1)

    def _features(self, x: Tensor) -> Tensor:
        return x.float()
