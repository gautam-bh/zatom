"""The eval launcher's best-checkpoint lookup (scripts/eval_bandgap/best_checkpoint.py).

Eval job 63638474 failed because the lookup printed the path to stdout and something in the
import chain printed "Type checking is disabled." there too, so the shell got a multi-line
"path". The script now writes the path to a file, so stdout noise cannot corrupt it.
"""

import subprocess
import sys
from pathlib import Path

import torch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_bandgap" / "best_checkpoint.py"


def _fake_last(tmp_path, best_path, monitor="val_matbench/loss"):
    state = {
        "callbacks": {
            "ModelCheckpoint{'monitor': 'global_step'}": {
                "monitor": "global_step",
                "best_model_path": str(tmp_path / "wrong.ckpt"),
            },
            f"ModelCheckpoint{{'monitor': '{monitor}'}}": {
                "monitor": monitor,
                "best_model_path": str(best_path),
                "best_model_score": torch.tensor(0.9994),
            },
        }
    }
    last = tmp_path / "last.ckpt"
    torch.save(state, last)
    return last


def _run(last, out, noise=False):
    cmd = [sys.executable]
    if noise:
        cmd += ["-c", "print('Type checking is disabled.'); import runpy, sys; "
                "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')",
                str(SCRIPT)]
    else:
        cmd += [str(SCRIPT)]
    cmd += [str(last), "--monitor", "val_matbench/loss", "--out", str(out)]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_writes_monitored_best_path_despite_stdout_noise(tmp_path):
    best = tmp_path / "multiprop-epoch@13-step@2827.ckpt"
    best.write_bytes(b"x")
    out = tmp_path / "best.txt"
    proc = _run(_fake_last(tmp_path, best), out, noise=True)
    assert proc.returncode == 0, proc.stderr
    assert out.read_text().strip() == str(best)


def test_fails_when_no_checkpoint_monitors_the_metric(tmp_path):
    best = tmp_path / "b.ckpt"
    best.write_bytes(b"x")
    out = tmp_path / "best.txt"
    proc = _run(_fake_last(tmp_path, best, monitor="val_mp20/loss"), out)
    assert proc.returncode != 0
    assert not out.exists()


def test_fails_when_best_path_is_missing_on_disk(tmp_path):
    out = tmp_path / "best.txt"
    proc = _run(_fake_last(tmp_path, tmp_path / "gone.ckpt"), out)
    assert proc.returncode != 0
    assert not out.exists()


def test_loads_checkpoints_that_pickle_repo_only_classes(tmp_path):
    # Real last.ckpt files pickle objects from this repo's zatom (e.g. hparams); run as a
    # script, Python must import the repo's zatom, not the older copy in the container.
    from zatom.models.architectures.guidance import GuidancePlan

    best = tmp_path / "b.ckpt"
    best.write_bytes(b"x")
    last = _fake_last(tmp_path, best)
    ck = torch.load(last, weights_only=False)
    ck["hyper_parameters"] = {"plan": GuidancePlan(copies=[], null_dataset=[], weights=[])}
    torch.save(ck, last)
    out = tmp_path / "best.txt"
    proc = _run(last, out)
    assert proc.returncode == 0, proc.stderr[-600:]
    assert out.read_text().strip() == str(best)
