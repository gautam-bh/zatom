"""Does the LoRA fine-tune actually use the band gap? Two checks on a checkpoint.

1. Paired loss test. Replays `evaluation_step` (`model.forward`, eval mode) on matbench val
   with fixed seeds, so each mode sees the same structures, flow times and noise, and changes
   only the band gap fed to the BandGapEmbedder:
     true     - the structure's own gap
     shuffled - another structure's gap (permuted within the batch, own RNG)
     null     - NaN (zero embedding, the CFG null token)
   If conditioning carries information, true < shuffled and true < null.
   The lengths loss is also reported without giant cells (max scaled length > 10).
2. Signal size. Norms of the conditioning terms summed into `embed_cond_sum` (time, dataset,
   spacegroup, band gap) on val batches, and the BandGapEmbedder's response curve over 0-8 eV.

Usage (repo root, GPU):
    shifter --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1 --module=gpu \
        --env=PROJECT_ROOT=$PWD python docs/plans/diag/bandgap_usage.py <ckpt>
Env: SEEDS (default "0 1 2").
"""

import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, ".")
from tests.predeploy.conftest import attach_stub_trainer, build_model, compose_cfg  # noqa: E402
from tests.predeploy.launcher import PROD_LAUNCHER, train_overrides  # noqa: E402
from zatom.flow import interpolants  # noqa: E402
from zatom.models.architectures.transformer.band_gap_embedder import BandGapEmbedder  # noqa: E402

KEYS = ["loss", "atom_types_loss", "frac_coords_loss", "lengths_scaled_loss", "angles_radians_loss"]
LEN_ROWS = []
_orig = interpolants.SDEMetricInterpolant.compute_loss


def recording_compute_loss(self, path, pred, *args, **kwargs):
    if self.key == "lengths_scaled":
        x1 = path.x_1[self.key][:, 0, :]
        err2 = ((pred[self.key][:, 0, :] - x1) ** 2).mean(-1)
        tf = self.time_factor(path.t[self.key]).reshape(-1)
        periodic = path.x_1["token_is_periodic"].any(-1)
        for i in torch.nonzero(periodic).flatten().tolist():
            LEN_ROWS.append(((tf[i] * err2[i]).item(), x1[i].max().item()))
    return _orig(self, path, pred, *args, **kwargs)


interpolants.SDEMetricInterpolant.compute_loss = recording_compute_loss

MODE = {"name": "true"}
SHUFFLE_GEN = torch.Generator(device="cpu")


def gap_pre_hook(module, args, kwargs):
    band_gap = args[0] if args else kwargs["band_gap"]
    if MODE["name"] == "shuffled":
        perm = torch.randperm(len(band_gap), generator=SHUFFLE_GEN).to(band_gap.device)
        band_gap = band_gap[perm]
    elif MODE["name"] == "null":
        band_gap = torch.full_like(band_gap, float("nan"))
    if args:
        args = (band_gap, *args[1:])
    else:
        kwargs["band_gap"] = band_gap
    return args, kwargs


def main():
    import hydra

    ckpt_path = sys.argv[1]
    seeds = [int(s) for s in os.environ.get("SEEDS", "0 1 2").split()]

    overrides = [o for o in train_overrides(PROD_LAUNCHER)
                 if o.split("=")[0] in ("experiment", "model/architecture")]
    cfg = compose_cfg([*overrides, "~logger", "model.compile=false",
                       "data.datamodule.num_workers.val=0"], tiny=False, cpu=False)
    datamodule = hydra.utils.instantiate(cfg.data.datamodule, _recursive_=False)
    datamodule.setup("fit")
    loader = datamodule.val_dataloader()[-1]

    model = build_model(cfg)
    attach_stub_trainer(model, datamodule, training=False)
    train_ds = datamodule.matbench_train_dataset
    model.set_band_gap_normalization(train_ds.shift, train_ds.scale)
    model.log = lambda *a, **k: None
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"], strict=True)
    print(f"ckpt {os.path.basename(ckpt_path)} step {state['global_step']}", flush=True)
    del state
    model = model.cuda().eval()
    mb_index = model.dataset_to_index["matbench"]

    owner = next(m for m in model.modules() if isinstance(getattr(m, "band_gap_embedder", None), BandGapEmbedder))
    embedder = owner.band_gap_embedder
    embedder.register_forward_pre_hook(gap_pre_hook, with_kwargs=True)

    # ---- capture conditioning-term norms (true mode, seed 0 only) ----
    NORMS = defaultdict(list)
    capture = {"on": False}

    def norm_hook(name):
        def hook(module, args, out):
            if not capture["on"]:
                return
            if name == "time":
                out = out.reshape(-1, 5, out.shape[-1]).mean(-2)  # 5 modality times per sample
            NORMS[name].append(out.detach().float().norm(dim=-1).cpu())
            if name == "band_gap":
                NORMS["_bg_vec"].append(out.detach().float().cpu())
        return hook

    owner.time_encoding.register_forward_hook(norm_hook("time"))
    owner.dataset_embedder.register_forward_hook(norm_hook("dataset"))
    owner.spacegroup_embedder.register_forward_hook(norm_hook("spacegroup"))
    embedder.register_forward_hook(norm_hook("band_gap"))

    # ---- 1. paired loss test ----
    results = defaultdict(lambda: defaultdict(list))  # mode -> key -> per-seed value
    gaps = []
    for seed in seeds:
        for mode in ("true", "shuffled", "null"):
            MODE["name"] = mode
            SHUFFLE_GEN.manual_seed(1000 + seed)
            torch.manual_seed(seed)
            LEN_ROWS.clear()
            capture["on"] = seed == seeds[0] and mode == "true"
            batch_means = defaultdict(list)
            with torch.no_grad():
                for batch in loader:
                    batch = batch.cuda()
                    assert (batch.dataset_idx == mb_index).all()
                    batch.node_is_periodic = torch.isin(batch.dataset_idx, model.periodic_datasets)[batch.batch]
                    if capture["on"]:
                        sh, sc = model.band_gap_norm
                        gaps.append(batch.y[:, 4].float().cpu() * sc + sh)
                    out = model.forward(batch)
                    for k in KEYS:
                        batch_means[k].append(out[k].item())
            for k in KEYS:
                results[mode][k].append(sum(batch_means[k]) / len(batch_means[k]))
            small = [w for w, mx in LEN_ROWS if mx <= 10]
            results[mode]["lengths_no_giant"].append(sum(small) / len(small))
            print(f"seed {seed} {mode:8s}: " + " ".join(
                f"{k.replace('_loss', '')} {results[mode][k][-1]:.4f}" for k in [*KEYS, "lengths_no_giant"]),
                flush=True)
    capture["on"] = False

    def mean_sd(v):
        t = torch.tensor(v)
        return t.mean().item(), (t.std().item() if len(v) > 1 else 0.0)

    print("\n## Paired loss test (matbench val, mean over seeds; delta = mode - true, per-seed paired)\n")
    print("| term | true | shuffled | null | shuffled - true | null - true |")
    print("|---|---|---|---|---|---|")
    for k in [*KEYS, "lengths_no_giant"]:
        row = [f"{mean_sd(results[m][k])[0]:.4f}" for m in ("true", "shuffled", "null")]
        deltas = []
        for m in ("shuffled", "null"):
            d = [a - b for a, b in zip(results[m][k], results["true"][k])]
            mu, sd = mean_sd(d)
            deltas.append(f"{mu:+.4f} ± {sd:.4f} ({100 * mu / mean_sd(results['true'][k])[0]:+.1f}%)")
        print(f"| {k.replace('_loss', '')} | " + " | ".join(row + deltas) + " |")

    # ---- 2. signal size ----
    print("\n## Conditioning-term norms (matbench val, seed 0, true gaps)\n")
    print("| term | mean L2 norm | median | p10 | p90 |")
    print("|---|---|---|---|---|")
    for name in ("time", "dataset", "spacegroup", "band_gap"):
        v = torch.cat(NORMS[name])
        q = torch.quantile(v, torch.tensor([0.5, 0.1, 0.9]))
        print(f"| {name} | {v.mean():.3f} | {q[0]:.3f} | {q[1]:.3f} | {q[2]:.3f} |")
    gaps = torch.cat(gaps)
    bg_norm = torch.cat(NORMS["band_gap"])
    metal = gaps < 0.1
    print(f"\nband gap embedding norm: metals (<0.1 eV, n={int(metal.sum())}) {bg_norm[metal].mean():.3f}, "
          f"non-metals (n={int((~metal).sum())}) {bg_norm[~metal].mean():.3f}")
    cond_sum = sum(torch.cat(NORMS[n]) for n in ("time", "dataset", "spacegroup"))  # upper bound on |sum|
    print(f"band gap norm / sum of other norms: mean {(bg_norm / cond_sum).mean():.3f}")

    print("\n## BandGapEmbedder response curve\n")
    grid = torch.tensor([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0], device="cuda")
    MODE["name"] = "true"
    with torch.no_grad():
        emb = embedder(grid, False).float().cpu()
    ref = emb[0]
    print("| gap (eV) | norm | dist from 0 eV | cos vs 0 eV | dist from previous |")
    print("|---|---|---|---|---|")
    for i, g in enumerate(grid.tolist()):
        prev = (emb[i] - emb[i - 1]).norm().item() if i else 0.0
        cos = torch.nn.functional.cosine_similarity(emb[i], ref, dim=0).item()
        print(f"| {g:g} | {emb[i].norm():.3f} | {(emb[i] - ref).norm():.3f} | {cos:.3f} | {prev:.3f} |")
    print(f"\n(null token = zero vector; |emb(4 eV) - emb(0 eV)| / mean |time emb| = "
          f"{(emb[7] - ref).norm() / torch.cat(NORMS['time']).mean():.3f})")


if __name__ == "__main__":
    main()
