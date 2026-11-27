"""Re-score fine-tuned checkpoints on the matbench val/test sets with fixed seeds.

The run's `val_matbench/lengths_scaled_loss` flipped between ~0.6 and ~1.3 on reruns of the
same step, and the test lengths loss (1.81) was ~3.5x the best checkpoint's val value (0.52).
This replays exactly what `evaluation_step` computes (`model.forward` in eval mode, the
logged value being the mean of per-batch means) for several seeds, so each seed sees the
same structures but different flow times t, and records every structure's weighted lengths
loss. It then reports how much of the loss a few large cells carry.

Usage (repo root, GPU):
    shifter --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1 --module=gpu \
        --env=PROJECT_ROOT=$PWD python docs/plans/diag/rescore_ckpt.py <tag>=<ckpt> [...]

Env: SEEDS (default "0 1 2"), SPLITS (default "val test"), OUT_DIR for the per-sample CSVs
(default $SCRATCH/zatom_eval/rescore).
"""

import csv
import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, ".")
from tests.predeploy.conftest import attach_stub_trainer, build_model, compose_cfg  # noqa: E402
from tests.predeploy.launcher import PROD_LAUNCHER, train_overrides  # noqa: E402
from zatom.flow import interpolants  # noqa: E402

ROWS = []
_orig = interpolants.SDEMetricInterpolant.compute_loss


def recording_compute_loss(self, path, pred, *args, **kwargs):
    if self.key == "lengths_scaled":
        x1 = path.x_1[self.key][:, 0, :]
        p = pred[self.key][:, 0, :]
        tf = self.time_factor(path.t[self.key]).reshape(-1)
        t = path.t[self.key].reshape(-1)
        periodic = path.x_1["token_is_periodic"].any(-1)
        err2 = ((p - x1) ** 2).mean(-1)
        for i in torch.nonzero(periodic).flatten().tolist():
            ROWS.append(dict(t=t[i].item(), tf=tf[i].item(), err2=err2[i].item(),
                             weighted=(tf[i] * err2[i]).item(), true_max=x1[i].max().item()))
    return _orig(self, path, pred, *args, **kwargs)


interpolants.SDEMetricInterpolant.compute_loss = recording_compute_loss
KEYS = ["loss", "atom_types_loss", "frac_coords_loss", "lengths_scaled_loss", "angles_radians_loss"]


def main():
    import hydra

    ckpts = dict(a.split("=", 1) for a in sys.argv[1:])
    seeds = [int(s) for s in os.environ.get("SEEDS", "0 1 2").split()]
    splits = os.environ.get("SPLITS", "val test").split()
    out_dir = os.environ.get("OUT_DIR", os.path.join(os.environ["SCRATCH"], "zatom_eval/rescore"))
    os.makedirs(out_dir, exist_ok=True)

    overrides = [o for o in train_overrides(PROD_LAUNCHER)
                 if o.split("=")[0] in ("experiment", "model/architecture")]
    cfg = compose_cfg([*overrides, "~logger", "model.compile=false",
                       "data.datamodule.num_workers.val=0", "data.datamodule.num_workers.test=0"],
                      tiny=False, cpu=False)
    datamodule = hydra.utils.instantiate(cfg.data.datamodule, _recursive_=False)
    datamodule.setup("fit")
    datamodule.setup("test")
    loaders = {"val": datamodule.val_dataloader()[-1], "test": datamodule.test_dataloader()[-1]}
    mb_index = None

    model = build_model(cfg)
    attach_stub_trainer(model, datamodule, training=False)
    train_ds = datamodule.matbench_train_dataset
    model.set_band_gap_normalization(train_ds.shift, train_ds.scale)
    model.log = lambda *a, **k: None
    model = model.cuda().eval()
    mb_index = model.dataset_to_index["matbench"]

    for tag, path in ckpts.items():
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"], strict=True)
        print(f"\n=== {tag}: {os.path.basename(path)} (step {state['global_step']}) ===", flush=True)
        del state
        for split in splits:
            for seed in seeds:
                torch.manual_seed(seed)
                ROWS.clear()
                batch_means = defaultdict(list)
                with torch.no_grad():
                    for batch in loaders[split]:
                        batch = batch.cuda()
                        assert (batch.dataset_idx == mb_index).all()
                        batch.node_is_periodic = torch.isin(batch.dataset_idx, model.periodic_datasets)[batch.batch]
                        out = model.forward(batch)
                        for k in KEYS:
                            batch_means[k].append(out[k].item())
                rows = ROWS[:]
                logged = {k: sum(v) / len(v) for k, v in batch_means.items()}
                w = sorted((r["weighted"] for r in rows), reverse=True)
                tot = sum(w)
                small = [r["weighted"] for r in rows if r["true_max"] <= 10]
                big = [r for r in rows if r["true_max"] > 10]
                big_hi_t = [r for r in big if r["tf"] >= 99.9]
                print(
                    f"{split:4s} seed {seed}: loss {logged['loss']:.4f} | atom {logged['atom_types_loss']:.4f} "
                    f"frac {logged['frac_coords_loss']:.4f} len {logged['lengths_scaled_loss']:.4f} "
                    f"ang {logged['angles_radians_loss']:.4f} || n={len(rows)} per-sample len mean "
                    f"{tot / len(rows):.4f}, w/o max-len>10 cells {sum(small) / len(small):.4f}; "
                    f"top-5 samples carry {sum(w[:5]) / tot:.1%}, top-1% {sum(w[:len(w) // 100]) / tot:.1%}; "
                    f"big cells {len(big)}, of which at t>=0.9: {len(big_hi_t)} "
                    f"(max weighted {w[0]:.0f})",
                    flush=True,
                )
                with open(os.path.join(out_dir, f"{tag}_{split}_seed{seed}.csv"), "w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                    wr.writeheader()
                    wr.writerows(rows)


if __name__ == "__main__":
    main()
