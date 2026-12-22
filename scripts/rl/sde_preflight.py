"""Pre-flight: does the GRPO rollout SDE sample like the eval sampler?

Generates N unconditional structures from the checkpoint with the eval sampler (TFT.sample)
and with the rollout SDE at each noise scale `a`, scores them with the structure worker
(validity, MP20 match, capped CHGNet relaxation, e_above_hull) and prints rates. Pick the
largest `a` whose valid and metastable rates are within ~5 points of the eval sampler.

Needs a running structure worker: bash scripts/rl/start_workers.sh <root> <gpu> (host).
  python scripts/rl/sde_preflight.py --ckpt <ckpt> --worker-root <root> --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "rl"))

from zatom.rl.policy import rollout  # noqa: E402
from zatom.rl.scoring import Scorer  # noqa: E402
from zatom.rl.trainer import to_structures  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--worker-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--a", type=float, nargs="+", default=[0.3, 0.7, 1.0])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--skip-eval", action="store_true", help="only the SDE arms (eval arm already done)")
    args = p.parse_args()

    from train_grpo import _load_generate_module

    gen = _load_generate_module()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = gen.build_model(argparse.Namespace(ckpt=args.ckpt, experiment="multiprop", architecture="tft_160M",
                                           out_dir=str(Path(args.out).parent), device=device))
    nn = torch.bincount(torch.load(REPO / "data/mp_20/num_nodes.pt", map_location="cpu"))
    kw = dict(dataset_index=m.dataset_to_index["matbench"], dataset_idx=m.dataset_to_idx["matbench"])
    mask_tok = m.hparams.sampling.mask_token_index
    scorer = Scorer(args.worker_root, backends=("structure",))
    work = Path(args.out).parent / "preflight_cifs"
    results = {}
    for name in ([] if args.skip_eval else ["eval"]) + [f"sde_a{a}" for a in args.a]:
        torch.manual_seed(0)
        structs = []
        for _ in range(args.n // args.batch):
            with torch.no_grad():
                if name == "eval":
                    out, batch = m.sample_and_decode(num_nodes_bincount=nn, spacegroups_bincount=None,
                                                     batch_size=args.batch, cfg_scale=0.0, steps=args.steps, **kw)
                else:
                    dense, _, _ = m.build_sampling_batch(nn, None, args.batch, **kw)
                    ro = rollout(m.model, dense, None, 0.0, steps=args.steps, a=float(name.split("a")[-1]))
                    out, batch = m.decode_samples(ro.final, ro.token_mask, ro.lengths)
            structs += to_structures(out, batch, mask_tok)
        d = work / name
        d.mkdir(parents=True, exist_ok=True)
        items = []
        for j, s in enumerate(structs):
            if s is not None:
                s.to(filename=str(d / f"{j}.cif"))
                items.append({"id": j, "cif": str(d / f"{j}.cif"), "out_dir": str(d)})
        res = scorer.request("structure", items)
        valid = np.array([bool(r.get("valid")) for r in res] + [False] * (len(structs) - len(res)))
        eh = np.array([r["ehull"] for r in res if r.get("valid")])
        results[name] = {
            "n": len(structs), "decoded": len(items), "valid_rate": float(valid.mean()),
            "metastable_rate": float((eh < 0.1).mean()) if len(eh) else None,
            "stable_rate": float((eh <= 0).mean()) if len(eh) else None,
            "median_ehull": float(np.median(eh)) if len(eh) else None,
            "known_rate": float(np.mean([bool(r.get("known")) for r in res if r.get("valid")])) if len(eh) else None,
        }
        print(name, json.dumps(results[name]), flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
