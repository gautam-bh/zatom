"""scripts/rl/export_checkpoint.py: GRPO state -> Lightning checkpoint the eval pipeline loads."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]


def _run(*args):
    return subprocess.run([sys.executable, str(REPO / "scripts/rl/export_checkpoint.py"), *map(str, args)],
                          capture_output=True, text=True)


def test_export_swaps_weights_and_keeps_lightning_metadata(tmp_path):
    base = {"state_dict": {"model.a": torch.zeros(2), "model.b": torch.ones(3)}, "hyper_parameters": {"x": 1},
            "optimizer_states": [{"big": torch.zeros(10)}], "epoch": 13, "global_step": 2827}
    torch.save(base, tmp_path / "base.ckpt")
    torch.save({"model": {"model.a": torch.full((2,), 5.0), "model.b": torch.full((3,), 7.0)}, "iteration": 40},
               tmp_path / "rl_state.pt")
    r = _run(tmp_path / "rl_state.pt", "--base", tmp_path / "base.ckpt", "--out", tmp_path / "out.ckpt")
    assert r.returncode == 0, r.stderr
    out = torch.load(tmp_path / "out.ckpt", weights_only=False)
    assert torch.equal(out["state_dict"]["model.a"], torch.full((2,), 5.0))
    assert out["hyper_parameters"] == {"x": 1} and out["optimizer_states"] == []
    assert out["grpo"]["iteration"] == 40 and out["global_step"] == 2827


def test_export_refuses_mismatched_keys(tmp_path):
    torch.save({"state_dict": {"model.a": torch.zeros(2)}}, tmp_path / "base.ckpt")
    torch.save({"model": {"model.zzz": torch.zeros(2)}, "iteration": 1}, tmp_path / "rl_state.pt")
    r = _run(tmp_path / "rl_state.pt", "--base", tmp_path / "base.ckpt", "--out", tmp_path / "out.ckpt")
    assert r.returncode != 0 and "key" in (r.stderr + r.stdout).lower()
    assert not (tmp_path / "out.ckpt").exists()
