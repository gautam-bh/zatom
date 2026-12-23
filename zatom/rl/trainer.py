"""GRPO trainer for the multi-property Zatom model (spec: 2026-12-22-grpo-stability-design.md).

One iteration:
1. Draw P condition sets (from MP20 rows) with a guidance setting each; this rank takes
   sets rank::world.
2. Roll out G structures per set (zatom.rl.policy.rollout), batching sets that share a
   guidance setting.
3. Decode to CIFs and score through the reward workers (structure, then ALIGNN/MEGNet only
   where a condition needs them); within-iteration duplicates are marked on this rank.
4. Rewards (zatom.rl.reward), group advantages, then `epochs` update passes. Each pass
   re-scores `n_train_steps` random sampling steps per rollout with gradients, adds the KL to
   the frozen reference, and accumulates; gradients are averaged across ranks once per pass
   (fixed sync point, since ranks may run different numbers of rollout calls).
5. Log metrics (rank 0) and checkpoint every iteration; resume from `rl_state.pt`.
"""

from __future__ import annotations

import copy
import json
import os
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist

from zatom.rl.conditions import (
    PROPERTIES,
    ConditionSet,
    load_mp20_labels,
    sample_condition_sets,
    to_condition_tensors,
)
from zatom.rl.grpo import group_advantages, grpo_step_loss
from zatom.rl.policy import kl_step, rollout, step_logprob, subset_rollout
from zatom.rl.reward import combine, condition_score, stability_score
from zatom.rl.scoring import mark_duplicates


@dataclass
class GRPOConfig:
    out_dir: str = "rl_run"
    P: int = 32
    G: int = 8
    steps: int = 100
    a: float = 0.7
    cutoff: float = 0.9
    lr: float = 3e-6
    clip: float = 0.2
    beta: float = 0.04
    epochs: int = 1
    n_train_steps: int = 10
    micro_batch: int = 16  # structures per gradient forward/backward (memory bound)
    grad_clip: float = 1.0
    max_iters: int = 1000
    max_train_hours: float = 10.5
    probe_every: int = 5
    probe_sets: int = 8
    seed: int = 0
    p_empty: float = 0.2
    scales: Tuple[float, ...] = (1, 2, 3, 5)
    p_per_property: float = 0.25
    floor: float = 0.25
    novelty_factor: float = 0.65
    num_nodes: Sequence[int] | None = None  # bincount of structure sizes; None = model's matbench
    labels_csv: str = "data/mp_20/raw/all.csv"
    init_state: str = ""  # earlier run's rl_state.pt: policy weights only (fresh counters/optimizer)


def should_continue(iteration: int, train_seconds: float, cfg: "GRPOConfig", world: int = 1) -> bool:
    """Same answer on every rank: ranks measure time separately (rank 0 also pays for the
    checkpoint write), so take the furthest-along rank's progress. A rank that stopped alone
    would leave the others blocked in the gradient all-reduce."""
    prog = torch.tensor([float(iteration), float(train_seconds)], dtype=torch.float64)
    if world > 1:
        if dist.get_backend() == "nccl":
            prog = prog.cuda()
        dist.all_reduce(prog, op=dist.ReduceOp.MAX)
    return bool(prog[0] < cfg.max_iters and prog[1] < cfg.max_train_hours * 3600)


def to_structures(out, batch, mask_token_index: int):
    """Decoded structures (None where the lattice is garbage), as generate_conditional.py."""
    from pymatgen.core import Lattice, Structure

    res, start = [], 0
    for i, n in enumerate(batch["num_atoms"].tolist()):
        types = out["atom_types"].narrow(0, start, n).clone()
        types[types == 0] = 1
        types[types == mask_token_index] = 1
        frac = out["frac_coords"].narrow(0, start, n)
        lengths = out["lengths_scaled"][i] * float(n) ** (1 / 3)
        angles = torch.rad2deg(out["angles_radians"][i])
        start += n
        try:
            res.append(Structure(
                Lattice.from_parameters(*lengths.flatten().cpu().tolist(), *angles.flatten().cpu().tolist()),
                types.cpu().tolist(), frac.cpu().numpy(), coords_are_cartesian=False,
            ))
        except Exception:  # noqa: BLE001 - garbage lattices are expected early on
            res.append(None)
    return res


def _f(x):
    return np.nan if x is None else float(x)


def compute_rewards(sets: List[ConditionSet], G: int, struct: List[dict], bg_alignn, bg_megnet,
                    eform, dup: np.ndarray, floor=0.25, novelty_factor=0.65):
    """Per-structure reward and iteration metrics. Structures are ordered set by set (G each)."""
    n = len(struct)
    cond = {k: np.full(n, np.nan) for k in PROPERTIES}
    for i, s in enumerate(sets):
        for name, v in s.values.items():
            cond[name][i * G:(i + 1) * G] = 1.0 if isinstance(v, list) else float(v)
    ehull = np.array([_f(r.get("ehull")) for r in struct])
    valid = np.array([bool(r.get("valid")) for r in struct]) & np.isfinite(ehull)
    pred = {
        "ehull": ehull,
        "bg_alignn": np.array([_f(x) for x in bg_alignn]),
        "bg_megnet": np.array([_f(x) for x in bg_megnet]),
        "eform_alignn": np.array([_f(x) for x in eform]),
        "chemsys_exact": np.array([bool(r.get("chemsys_exact")) for r in struct]),
        "chemsys_jaccard": np.array([_f(r.get("chemsys_jaccard")) for r in struct]),
        "required_frac": np.array([_f(r.get("required_frac")) for r in struct]),
    }
    S = stability_score(np.nan_to_num(ehull, nan=1.0), np.array([_f(r.get("rms_dist")) for r in struct]))
    C = condition_score(pred, cond)
    known = np.array([bool(r.get("known")) for r in struct])
    R = combine(valid, S, C, known | dup, floor=floor, novelty_factor=novelty_factor)

    def rate(mask, ok):
        m = mask & valid
        return float(ok[m].mean()) if m.any() else float("nan")

    eh = np.where(valid, ehull, np.nan)
    req = {k: ~np.isnan(cond[k]) for k in PROPERTIES}
    metrics = {
        "reward_mean": float(R.mean()),
        "valid_rate": float(valid.mean()),
        "metastable_rate": rate(np.ones(n, bool), eh < 0.1),
        "stable_rate": rate(np.ones(n, bool), eh <= 0.0),
        "known_rate": rate(np.ones(n, bool), known),
        "dup_rate": float(dup.mean()),
        "stability_mean": float(S[valid].mean()) if valid.any() else float("nan"),
        "ok_band_gap": rate(req["band_gap"], (np.abs(pred["bg_alignn"] - cond["band_gap"]) < 0.5)
                            & (np.abs(pred["bg_megnet"] - cond["band_gap"]) < 0.5)),
        "ok_formation_energy_per_atom": rate(req["formation_energy_per_atom"],
                                             np.abs(pred["eform_alignn"] - cond["formation_energy_per_atom"]) < 0.1),
        "ok_chemical_system": rate(req["chemical_system"], pred["chemsys_exact"]),
        "ok_required_elements": rate(req["required_elements"], pred["required_frac"] == 1.0),
    }
    return R, metrics


class GRPOTrainer:
    def __init__(self, model, scorer, cfg: GRPOConfig, rank: int = 0, world: int = 1):
        self.model, self.scorer, self.cfg = model, scorer, cfg
        self.rank, self.world = rank, world
        assert cfg.P >= world, f"P={cfg.P} condition sets cannot cover {world} ranks"
        self.device = next(model.parameters()).device
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.policy = model.model  # TFT
        self.ref = copy.deepcopy(self.policy).eval()
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.model.eval()  # deterministic forwards (dropout off); gradients still flow
        self.optimizer = torch.optim.Adam([p for p in self.policy.parameters() if p.requires_grad], lr=cfg.lr)
        self.labels = load_mp20_labels(cfg.labels_csv)
        self.num_nodes = (torch.tensor(cfg.num_nodes) if cfg.num_nodes is not None
                          else model.num_nodes_bincount["matbench"])
        self.iteration, self.train_seconds = 0, 0.0
        self.rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed + 1000 * rank)
        self._load()

    # ---------------------------------------------------------------- state
    def _state_path(self):
        return self.out / "rl_state.pt"

    def _save(self):
        rng = {"torch": torch.get_rng_state(), "numpy_gen": self.rng.bit_generator.state,
               "python": random.getstate(),
               "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        torch.save(rng, self.out / f".rng_rank{self.rank}.tmp")
        os.replace(self.out / f".rng_rank{self.rank}.tmp", self.out / f"rl_rng_rank{self.rank}.pt")
        if self.world > 1:  # every rank's RNG is on disk before the state names this iteration
            dist.barrier()
        if self.rank == 0:
            state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                     "iteration": self.iteration, "train_seconds": self.train_seconds,
                     "config": asdict(self.cfg)}
            torch.save(state, self.out / ".rl_state.tmp")
            os.replace(self.out / ".rl_state.tmp", self._state_path())

    def _load(self):
        if not self._state_path().exists():
            if self.cfg.init_state:
                # Follow-up run: start the policy from an earlier run's weights. The reference
                # model was copied from the base checkpoint before this, so KL stays to epoch 13.
                prev = torch.load(self.cfg.init_state, map_location="cpu", weights_only=False)
                self.model.load_state_dict(prev["model"])
                if self.rank == 0:
                    print(f"initialised policy from {self.cfg.init_state} (iteration {prev.get('iteration')})",
                          flush=True)
            return
        state = torch.load(self._state_path(), map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.iteration, self.train_seconds = state["iteration"], state["train_seconds"]
        rng_path = self.out / f"rl_rng_rank{self.rank}.pt"
        if rng_path.exists():
            rng = torch.load(rng_path, weights_only=False)
            torch.set_rng_state(rng["torch"])
            self.rng.bit_generator.state = rng["numpy_gen"]
            random.setstate(rng["python"])
            if rng["cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng["cuda"])
        # Metrics rows beyond the restored iteration came from work that was never saved
        mpath = self.out / "metrics.jsonl"
        if self.rank == 0 and mpath.exists():
            rows = [l for l in mpath.read_text().splitlines() if l.strip()]
            keep = [l for l in rows if json.loads(l)["iteration"] <= self.iteration]
            mpath.write_text("".join(l + "\n" for l in keep))

    # ---------------------------------------------------------------- rollouts + rewards
    def _guidance_buckets(self, sets: List[ConditionSet]):
        buckets = defaultdict(list)
        for i, s in enumerate(sets):
            key = ("pp", json.dumps(s.guidance, sort_keys=True), i) if isinstance(s.guidance, dict) \
                else ("shared", float(s.guidance))
            buckets[key].append(i)
        return list(buckets.values())

    def _rollouts(self, sets: List[ConditionSet]):
        G, m = self.cfg.G, self.model
        names = list(self.policy.model.property_names)
        results = []  # (set indices, Rollout, structures)
        for idx in self._guidance_buckets(sets):
            sub = [sets[i] for i in idx]
            B = len(sub) * G
            dense, _, _ = m.build_sampling_batch(
                self.num_nodes, None, B, dataset_index=m.dataset_to_index["matbench"],
                dataset_idx=m.dataset_to_idx["matbench"],
            )
            cond = to_condition_tensors(sub, G, names, self.policy.vocab_size, self.device)
            ro = rollout(self.policy, dense, cond, sub[0].guidance, steps=self.cfg.steps,
                         a=self.cfg.a, cutoff=self.cfg.cutoff)
            out, batch = m.decode_samples(ro.final, ro.token_mask, ro.lengths)
            structs = to_structures(out, batch, m.hparams.sampling.mask_token_index)
            results.append((idx, ro, structs))
        return results

    def _score(self, sets, structs: List, tag: str):
        """Score structures ordered set by set (G each). Returns rewards, metrics."""
        G = self.cfg.G
        d = self.out / "iters" / tag / f"rank{self.rank}"
        d.mkdir(parents=True, exist_ok=True)
        items, struct_res = [], [None] * len(structs)
        for j, s in enumerate(structs):
            if s is None:
                struct_res[j] = {"valid": False, "error": "decode"}
                continue
            cif = d / f"s{j:04d}.cif"
            s.to(filename=str(cif))
            v = sets[j // G].values
            items.append({"id": j, "cif": str(cif), "out_dir": str(d),
                          "chemical_system": v.get("chemical_system"),
                          "required_elements": v.get("required_elements")})
        for r in self.scorer.request("structure", items):
            struct_res[r["id"]] = r
        bg_a, bg_m, ef = [None] * len(structs), [None] * len(structs), [None] * len(structs)
        al_items, mg_items = [], []
        for j, r in enumerate(struct_res):
            v = sets[j // G].values
            if not r.get("valid") or not r.get("relaxed_cif"):
                continue
            want = (["bg"] if "band_gap" in v else []) + (["eform"] if "formation_energy_per_atom" in v else [])
            if want:
                al_items.append({"id": j, "cif": r["relaxed_cif"], "want": want})
            if "band_gap" in v:
                mg_items.append({"id": j, "cif": r["relaxed_cif"]})
        for r in self.scorer.request("alignn", al_items):
            bg_a[r["id"]], ef[r["id"]] = r.get("bg"), r.get("eform")
        for r in self.scorer.request("megnet", mg_items):
            bg_m[r["id"]] = r.get("bg")
        dup = mark_duplicates([s if struct_res[j].get("valid") else None for j, s in enumerate(structs)])
        return compute_rewards(sets, G, struct_res, bg_a, bg_m, ef, dup,
                               floor=self.cfg.floor, novelty_factor=self.cfg.novelty_factor)

    # ---------------------------------------------------------------- update
    def _allreduce_grads(self):
        if self.world == 1:
            return
        for p in self.policy.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= self.world

    def _update(self, rollouts: List[Tuple]):
        stats = defaultdict(list)
        # Weight each rollout batch by its structure count (per-structure average over the rank)
        n_total = max(1, sum(len(A) for _, A in rollouts))
        for _ in range(self.cfg.epochs):
            self.optimizer.zero_grad(set_to_none=False)
            for ro, A in rollouts:
                steps = random.sample(range(len(ro.ts)), min(self.cfg.n_train_steps, len(ro.ts)))
                for idx in torch.arange(len(A)).split(self.cfg.micro_batch):
                    sub = ro if len(idx) == len(A) else subset_rollout(ro, idx)
                    A_sub = A[idx.to(A.device)]
                    for k in steps:
                        logp, d_new = step_logprob(self.policy, sub, k)
                        with torch.no_grad():
                            _, d_ref = step_logprob(self.ref, sub, k)
                        kl = kl_step(d_new, d_ref, sub.token_mask)
                        loss, st = grpo_step_loss(logp, sub.logp_old[k], A_sub, kl, clip=self.cfg.clip,
                                                  beta=self.cfg.beta)
                        (loss * (len(idx) / n_total) / len(steps)).backward()
                        for key, val in st.items():
                            stats[key].append(val)
            self._allreduce_grads()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
            self.optimizer.step()
        return {k: float(np.mean(v)) for k, v in stats.items()}

    # ---------------------------------------------------------------- loop
    def _reduce_metrics(self, metrics: Dict[str, float], n: int) -> Dict[str, float]:
        """Average metrics over ranks, weighted by structure count (NaN-safe)."""
        if self.world == 1:
            return metrics
        keys = sorted(metrics)
        vals = torch.tensor([[0.0 if np.isnan(metrics[k]) else metrics[k] * n for k in keys],
                             [0.0 if np.isnan(metrics[k]) else float(n) for k in keys]], device=self.device)
        dist.all_reduce(vals)
        return {k: float(vals[0, i] / vals[1, i]) if vals[1, i] > 0 else float("nan") for i, k in enumerate(keys)}

    def iterate(self):
        t0 = time.time()
        cfg = self.cfg
        all_sets = sample_condition_sets(self.labels, cfg.P, self.rng, p_empty=cfg.p_empty,
                                         scales=cfg.scales, p_per_property=cfg.p_per_property)
        mine = list(range(self.rank, cfg.P, self.world))
        sets = [all_sets[i] for i in mine]
        results = self._rollouts(sets)
        order, structs = [], []
        for idx, ro, ss in results:
            order += idx
            structs += ss
        ordered_sets = [sets[i] for i in order]
        t_roll = time.time() - t0
        R, metrics = self._score(ordered_sets, structs, f"it{self.iteration + 1:05d}")
        t_score = time.time() - t0 - t_roll
        R = torch.tensor(R, dtype=torch.float32, device=self.device)
        groups = torch.arange(len(ordered_sets), device=self.device).repeat_interleave(cfg.G)
        A_all = group_advantages(R, groups)
        pos, ro_adv = 0, []
        for idx, ro, ss in results:
            n = len(idx) * cfg.G
            ro_adv.append((ro, A_all[pos:pos + n]))
            pos += n
        upd = self._update(ro_adv)
        t_upd = time.time() - t0 - t_roll - t_score
        metrics = self._reduce_metrics({**metrics, **upd}, len(structs))
        self.iteration += 1
        dt = time.time() - t0
        self.train_seconds += dt
        row = {"iteration": self.iteration, **metrics, "t_rollout": t_roll, "t_score": t_score,
               "t_update": t_upd, "t_iter": dt, "train_hours": self.train_seconds / 3600}
        if torch.cuda.is_available():
            row["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        if cfg.probe_every and self.iteration % cfg.probe_every == 0:
            row.update(self.probe())
        if self.rank == 0:
            with open(self.out / "metrics.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
        self._save()
        return row

    @torch.no_grad()
    def probe(self) -> Dict[str, float]:
        """Fixed condition sets sampled with the *eval* sampler (TFT.sample), scored alike."""
        cfg, m = self.cfg, self.model
        rng = np.random.default_rng(12345)
        sets = sample_condition_sets(self.labels, cfg.probe_sets * self.world, rng, p_empty=cfg.p_empty,
                                     scales=cfg.scales, p_per_property=0.0)[self.rank::self.world]
        names = list(self.policy.model.property_names)
        structs = []
        for s in sets:
            cond = to_condition_tensors([s], cfg.G, names, self.policy.vocab_size, self.device)
            out, batch = m.sample_and_decode(
                num_nodes_bincount=self.num_nodes, spacegroups_bincount=None, batch_size=cfg.G,
                cfg_scale=s.guidance, dataset_index=m.dataset_to_index["matbench"],
                dataset_idx=m.dataset_to_idx["matbench"], steps=cfg.steps, conditions=cond,
            )
            structs += to_structures(out, batch, m.hparams.sampling.mask_token_index)
        _, metrics = self._score(sets, structs, f"probe{self.iteration:05d}")
        metrics = self._reduce_metrics(metrics, len(structs))
        return {f"probe_{k}": v for k, v in metrics.items()}

    def run(self):
        while should_continue(self.iteration, self.train_seconds, self.cfg, self.world):
            row = self.iterate()
            if self.rank == 0:
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
                      flush=True)
