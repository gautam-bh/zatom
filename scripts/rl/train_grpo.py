"""GRPO fine-tuning entry point (one process per GPU; torchrun or a single process).

Reward workers must already be running for each rank (scripts/rl/start_workers.sh
<worker_root>/rank<r> <gpu>), outside the container. Resumes from <out_dir>/rl_state.pt.

  torchrun --nproc_per_node 4 scripts/rl/train_grpo.py --ckpt <multiprop.ckpt> \
      --out-dir <dir> --worker-root <dir> [--P 32 --G 8 --lr 3e-6 ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from zatom.rl.scoring import Scorer  # noqa: E402
from zatom.rl.trainer import GRPOConfig, GRPOTrainer  # noqa: E402


def _load_generate_module():
    spec = importlib.util.spec_from_file_location(
        "generate_conditional", REPO / "scripts" / "eval_bandgap" / "generate_conditional.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--experiment", default="multiprop")
    p.add_argument("--architecture", default="tft_160M")
    p.add_argument("--worker-root", required=True)
    p.add_argument("--num-nodes-file", default="data/mp_20/num_nodes.pt")
    p.add_argument("--score-timeout", type=float, default=3600)
    p.add_argument("--device", default=None, help="default: cuda:<local rank> if available, else cpu")
    for f in dataclasses.fields(GRPOConfig):
        if f.name == "num_nodes":
            continue
        flag = "--" + f.name.replace("_", "-")
        if f.name == "scales":
            p.add_argument(flag, type=float, nargs="+", default=list(f.default))
        else:
            p.add_argument(flag, type=type(f.default), default=f.default)
    return p.parse_args()


def main():
    a = parse_args()
    # torchrun sets RANK/WORLD_SIZE/LOCAL_RANK; under `srun` take them from Slurm
    env = os.environ
    world = int(env.get("WORLD_SIZE", env.get("SLURM_NTASKS", 1)))
    rank = int(env.get("RANK", env.get("SLURM_PROCID", 0)))
    local = int(env.get("LOCAL_RANK", env.get("SLURM_LOCALID", 0)))
    os.environ.update(WORLD_SIZE=str(world), RANK=str(rank), LOCAL_RANK=str(local))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29511")
    device = a.device or (f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if world > 1:
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")

    gen = _load_generate_module()
    model = gen.build_model(argparse.Namespace(
        ckpt=a.ckpt, experiment=a.experiment, architecture=a.architecture, out_dir=a.out_dir,
        device=device,
    ))
    num_nodes = torch.bincount(torch.load(a.num_nodes_file, map_location="cpu")).tolist()
    cfg = GRPOConfig(**{f.name: (tuple(getattr(a, f.name)) if f.name == "scales" else getattr(a, f.name))
                        for f in dataclasses.fields(GRPOConfig) if f.name != "num_nodes"},
                     num_nodes=num_nodes)
    scorer = Scorer(Path(a.worker_root) / f"rank{rank}", timeout=a.score_timeout)
    trainer = GRPOTrainer(model, scorer, cfg, rank=rank, world=world)
    if rank == 0:
        print(f"GRPO: iteration {trainer.iteration}, {trainer.train_seconds / 3600:.2f} h trained, "
              f"world {world}", flush=True)
    trainer.run()
    from zatom.rl.trainer import should_continue

    done = not should_continue(trainer.iteration, trainer.train_seconds, cfg, world)
    if world > 1:
        dist.barrier()
    if done and rank == 0:
        (Path(a.out_dir) / "DONE").touch()
    if done:
        scorer.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
