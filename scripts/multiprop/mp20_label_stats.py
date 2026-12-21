"""Standardisation statistics for the multiprop scalar conditions, over the MP20 train split.

The train split is the first 27,138 rows of the processed MP20 dataset (see
`zatom/data/joint_datamodule.py`); labels come from `data/mp_20/raw/all.csv` by material id.

Output on 2026-12-20 (copied into configs/experiment/multiprop.yaml):
    e_above_hull: shift 0.0175 scale 0.0233
    formation_energy_per_atom: shift -1.2198 scale 1.0294
Usage: PYTHONPATH=. python scripts/multiprop/mp20_label_stats.py
"""

import torch

from zatom.data.components.property_labels import load_mp20_props

TRAIN_ROWS = 27138

if __name__ == "__main__":
    ids = torch.load("data/mp_20/processed/mp20.pt", weights_only=False)[0]["id"][:TRAIN_ROWS]
    table = load_mp20_props("data/mp_20/raw/all.csv")
    values = torch.stack([table[i] for i in ids])
    for j, name in ((1, "e_above_hull"), (2, "formation_energy_per_atom")):
        print(f"{name}: shift {values[:, j].mean():.4f} scale {values[:, j].std():.4f}")
