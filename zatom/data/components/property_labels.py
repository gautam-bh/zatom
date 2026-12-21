"""Labels for multi-property conditioning.

- `props`: a (1, 3) float tensor per structure, columns `PROP_COLUMNS`, NaN = unknown. MP20 fills
  it from the public MP20 `all.csv` (Materials Project DFT values, keyed by material id); every
  other dataset gets NaN (matbench's band gap still comes from its own target).
- Element sets are computed from the atoms at batch time: the exact chemical system as a multi-hot
  vector over atomic numbers, and a random non-empty subset of it as "required elements".
"""

from typing import Dict

import pandas as pd
import torch
from torch import Tensor
from torch_geometric.data import Data

PROP_COLUMNS = ("band_gap", "e_above_hull", "formation_energy_per_atom")


def load_mp20_props(csv_path: str) -> Dict[str, Tensor]:
    """Read MP20 labels as {material_id: (3,) float32 tensor in `PROP_COLUMNS` order}."""
    df = pd.read_csv(csv_path, usecols=["material_id", *PROP_COLUMNS])
    values = torch.tensor(df[list(PROP_COLUMNS)].to_numpy(), dtype=torch.float32)
    return dict(zip(df["material_id"], values))


def mp20_props_transform(data: Data, table: Dict[str, Tensor]) -> Data:
    """Attach MP20 labels to `data` (raises KeyError for an id missing from `table`)."""
    data.props = table[data.id].view(1, len(PROP_COLUMNS)).clone()
    return data


def nan_props_transform(data: Data) -> Data:
    """Attach all-unknown labels, so these structures batch together with labelled ones."""
    data.props = torch.full((1, len(PROP_COLUMNS)), float("nan"))
    return data


def element_multihot(atom_types: Tensor, real_mask: Tensor, num_elements: int) -> Tensor:
    """Multi-hot (B, num_elements) of the elements present in each structure (index = Z).

    Args:
        atom_types: Dense (B, N) atomic numbers.
        real_mask: (B, N) True for real atoms; padding and anything outside 1..num_elements-1
            (e.g. the mask token) never set a bit.
        num_elements: Multi-hot width.
    """
    valid = real_mask & (atom_types > 0) & (atom_types < num_elements)
    index = torch.where(valid, atom_types, torch.zeros_like(atom_types))
    out = torch.zeros(atom_types.shape[0], num_elements, device=atom_types.device)
    out.scatter_(1, index, 1.0)
    out[:, 0] = 0.0  # index 0 only ever comes from invalid positions
    return out


def sample_required_subset(multihot: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """A random non-empty subset of each row's elements (empty rows stay empty).

    Per row: the subset size k is uniform on 1..n (n = elements present), then k of the present
    elements are chosen uniformly.
    """
    present = multihot > 0
    n = present.sum(dim=-1)
    u = torch.rand(n.shape, generator=generator, device="cpu").to(multihot.device)
    k = (u * n).floor().long() + 1  # uniform on 1..n (n = 0 rows are masked out below)
    scores = torch.rand(multihot.shape, generator=generator, device="cpu").to(multihot.device)
    scores = torch.where(present, scores, torch.full_like(scores, -1.0))
    ranks = scores.argsort(dim=-1, descending=True).argsort(dim=-1)
    keep = present & (ranks < k.unsqueeze(-1))
    return keep.to(multihot.dtype)
