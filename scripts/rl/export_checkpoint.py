"""Turn a GRPO rl_state.pt into a Lightning checkpoint the eval pipeline loads unchanged.

Copies the base (pre-RL) checkpoint, replaces its state_dict with the GRPO weights (the key
sets must match exactly), drops optimizer/LR-scheduler state and records GRPO provenance.

  python scripts/rl/export_checkpoint.py <rl_state.pt> --base <multiprop.ckpt> --out <out.ckpt>
"""

import argparse
import os
import sys

import torch

# Checkpoints pickle objects from this repo's zatom; without this the container's older
# installed zatom gets imported on unpickling and fails (AttributeError: LabelEmbedder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("rl_state")
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rl = torch.load(a.rl_state, map_location="cpu", weights_only=False)
    ckpt = torch.load(a.base, map_location="cpu", weights_only=False)  # nosec - our own file
    base_keys, rl_keys = set(ckpt["state_dict"]), set(rl["model"])
    if base_keys != rl_keys:
        sys.exit(f"ERROR: state_dict key mismatch: {len(base_keys - rl_keys)} only in base "
                 f"(e.g. {sorted(base_keys - rl_keys)[:3]}), {len(rl_keys - base_keys)} only in GRPO state "
                 f"(e.g. {sorted(rl_keys - base_keys)[:3]})")
    ckpt["state_dict"] = rl["model"]
    ckpt["optimizer_states"] = []
    ckpt["lr_schedulers"] = []
    ckpt["grpo"] = {"iteration": rl.get("iteration"), "train_seconds": rl.get("train_seconds"),
                    "config": rl.get("config"), "base_ckpt": os.path.abspath(a.base)}
    tmp = a.out + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, a.out)
    print(f"exported GRPO iteration {rl.get('iteration')} -> {a.out}")


if __name__ == "__main__":
    main()
