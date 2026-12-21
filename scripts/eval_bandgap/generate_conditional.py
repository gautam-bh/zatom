"""Generate property-conditioned crystal samples from a fine-tuned Zatom checkpoint.

Sweeps a set of target band gaps, samples `num_per_target` structures for each via
classifier-free guidance, and writes CIFs plus a manifest CSV recording each structure's
target band gap (needed downstream to score conditioning accuracy).

Run inside the zatom container (needs torch + the zatom package), on a GPU node:

    shifter python scripts/eval_bandgap/generate_conditional.py \
        --ckpt logs/finetune_fm/runs/<run>/checkpoints/last.ckpt \
        --out-dir $SCRATCH/zatom_eval/bandgap_gen \
        --targets 0.5 1.0 2.0 3.0 4.0 \
        --num-per-target 200 --batch-size 50 --cfg-scale 3.0

Multi-property models (`--experiment multiprop`) take any subset of properties, each optional:

    ... --cond band_gap=3.0 --cond e_above_hull=0 --cond chemical_system=Li-Fe-O \
        --guidance 3.0                                  # one shared strength, or
        --guidance band_gap=4 --guidance e_above_hull=2 --guidance chemical_system=2
    ... --cond required_elements=Li --exclude Pb-Cd    # must contain Li; never Pb or Cd

`--cond band_gap=X` replaces the `--targets` sweep with that single target.
"""

import argparse
import json
import os
import warnings
from pathlib import Path

import rootutils

ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import open_dict  # noqa: E402

from zatom import register_custom_omegaconf_resolvers  # noqa: E402


SCALAR_PROPERTIES = ("band_gap", "e_above_hull", "formation_energy_per_atom")
ELEMENT_SET_PROPERTIES = ("chemical_system", "required_elements")
# Label ranges seen in training (MP20 / matbench); a target outside is allowed, but warned about
TRAINING_RANGE = {
    "band_gap": (0.0, 18.0),
    "e_above_hull": (0.0, 0.08),
    "formation_energy_per_atom": (-5.2, 0.08),
}


def parse_elements(text: str) -> list[int]:
    """`Li-Fe-O` -> atomic numbers [3, 26, 8]; raises ValueError naming any unknown symbol."""
    from pymatgen.core.periodic_table import Element

    numbers = []
    for symbol in text.split("-"):
        if not Element.is_valid_symbol(symbol):
            raise ValueError(f"Unknown element symbol {symbol!r} in {text!r} (symbols are case-sensitive)")
        numbers.append(Element(symbol).Z)
    return numbers


def parse_conditions(
    conds: list[str], guidance: list[str]
) -> tuple[dict[str, float | list[int]], float | dict[str, float] | None]:
    """Parse `--cond NAME=VALUE` and `--guidance S | NAME=S` arguments.

    Returns:
        ({property: float or atomic numbers}, shared strength, per-property dict, or None).
    """
    parsed: dict[str, float | list[int]] = {}
    for item in conds:
        name, _, value = item.partition("=")
        if name in SCALAR_PROPERTIES:
            parsed[name] = float(value)
            low, high = TRAINING_RANGE[name]
            if not low <= parsed[name] <= high:
                warnings.warn(f"{name}={parsed[name]} is outside the training range [{low}, {high}]")
        elif name in ELEMENT_SET_PROPERTIES:
            parsed[name] = parse_elements(value)
        else:
            raise ValueError(
                f"Unknown property {name!r}; expected one of {SCALAR_PROPERTIES + ELEMENT_SET_PROPERTIES}"
            )
    if "chemical_system" in parsed and "required_elements" in parsed:
        outside = set(parsed["required_elements"]) - set(parsed["chemical_system"])
        if outside:
            warnings.warn(f"required elements {sorted(outside)} are not in the chemical system")

    strength: float | dict[str, float] | None = None
    if guidance:
        named = ["=" in g for g in guidance]
        if all(named):
            strength = {g.split("=")[0]: float(g.split("=")[1]) for g in guidance}
        elif not any(named) and len(guidance) == 1:
            strength = float(guidance[0])
        else:
            raise ValueError("Give one shared --guidance S, or one --guidance NAME=S per property")
    return parsed, strength


DEFAULT_BAND_GAP_TARGETS = [0.5, 1.0, 2.0, 3.0, 4.0]


def resolve_targets(
    targets: list[float] | None, fixed: dict, property_names: list[str]
) -> list[float]:
    """Band gap targets to sweep; [nan] = band gap unset (unconditioned in that property).

    A band gap model always sweeps (its only condition). A multi-property model conditions on
    band gap only when asked, via `--cond band_gap=X` or an explicit `--targets` list.
    """
    if targets is not None and "band_gap" in fixed:
        raise ValueError("Give band gap as --cond band_gap=X or --targets, not both")
    if "band_gap" in fixed:
        return [float(fixed["band_gap"])]
    if targets is not None:
        return list(targets)
    if list(property_names) == ["band_gap"]:
        return list(DEFAULT_BAND_GAP_TARGETS)
    return [float("nan")]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, help="Path to the LoRA fine-tuned checkpoint")
    p.add_argument("--out-dir", required=True, help="Output directory for CIFs + manifest")
    p.add_argument(
        "--targets", type=float, nargs="+", default=None,
        help="Target band gaps in eV (default: 0.5 1 2 3 4 for band gap models; none, i.e. band gap "
        "unconditioned, for multi-property models)",
    )
    p.add_argument("--num-per-target", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--cfg-scale", type=float, default=3.0, help="Shared guidance (if no --guidance)")
    p.add_argument(
        "--cond", action="append", default=[], metavar="NAME=VALUE",
        help="Set a property (repeatable): band_gap, e_above_hull, formation_energy_per_atom, "
        "chemical_system (exact, e.g. Li-Fe-O), required_elements (e.g. Li)",
    )
    p.add_argument(
        "--guidance", action="append", default=[], metavar="S | NAME=S",
        help="Shared guidance strength, or one per set property (repeatable)",
    )
    p.add_argument("--exclude", default=None, help="Elements never to sample, e.g. Pb-Cd")
    p.add_argument("--steps", type=int, default=100, help="ODE integration steps")
    p.add_argument("--architecture", default="tft_160M")
    p.add_argument(
        "--experiment",
        default="lora_bandgap",
        help="Experiment config the checkpoint was trained with (lora_bandgap | fullft_bandgap)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--num-nodes-file", default=None,
        help="num_nodes.pt whose bincount sets the sampled structure sizes (default: matbench's). "
        "E.g. data/mp_20/num_nodes.pt to sample the pretrained model at MP20 sizes",
    )
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return p.parse_args()


def build_model(args):
    """Instantiate the lit module from the checkpoint's experiment config and load weights."""
    register_custom_omegaconf_resolvers()
    initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3")
    cfg = compose(
        config_name="train_fm",
        overrides=[
            f"experiment={args.experiment}",
            f"model/architecture={args.architecture}",
            # Compose API has no hydra runtime context, so anything that resolves
            # ${hydra:...} must be overridden explicitly.
            "name=bandgap_generation",
            f"paths.viz_dir={args.out_dir}",
            f"paths.output_dir={args.out_dir}",
        ],
    )

    # Match eval_fm.py: datasets configs are consumed as plain dicts, not instantiated
    with open_dict(cfg):
        for dataset in cfg.model.datasets:
            cfg.model.datasets[dataset].pop("_target_", None)

    model = instantiate(cfg.model)
    # No `model.configure_model()`: it needs an attached Trainer and only does trainer-side
    # setup (FSDP ignored modules, compile, W&B gradient logging), none of which sampling uses.

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)  # nosec
    state_dict = ckpt["state_dict"]
    # A pretrained (non-LoRA) checkpoint stores each LoRA-targeted projection as `<proj>.weight`;
    # the LoRA wrapper holds it as `<proj>.linear.weight`. Without this rename those 104
    # attention weights silently stay randomly initialized under strict=False.
    model_keys = set(model.state_dict())
    for key in [k for k in state_dict if k not in model_keys]:
        lora_key = key.replace(".weight", ".linear.weight").replace(".bias", ".linear.bias")
        if lora_key in model_keys and lora_key not in state_dict:
            state_dict[lora_key] = state_dict.pop(key)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # Only the newly added LoRA adapters (lora_B is zero-initialized, so they are a no-op) and
    # the band gap embedder may be absent, as when sampling the pretrained model.
    new_modules = ("lora_", "_embedder.", "_block_proj.", "_output_proj.")
    bad_missing = [k for k in missing if not any(s in k for s in new_modules)]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Checkpoint does not fit the model: {len(bad_missing)} missing (e.g. {bad_missing[:3]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:3]})"
        )
    if missing:
        print(f"NOTE: {len(missing)} LoRA/band gap embedder keys absent (expected for a pretrained ckpt)")

    # `max_num_nodes` (the padded length) is normally set inside `forward`, which sampling never
    # calls, so `sample_and_decode` would fail with AttributeError. Mirror `forward` here.
    model.max_num_nodes = max(
        len(model.num_nodes_bincount[dataset]) - 1
        for dataset, dataset_cfg in model.hparams.datasets.items()
        if dataset_cfg.proportion > 0.0
    )
    if getattr(model.model, "jvp_attn", False):
        model.max_num_nodes = 1 << (max(model.max_num_nodes, 32) - 1).bit_length()

    model = model.to(args.device)
    model.eval()
    return model


@torch.no_grad()
def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    cif_dir = out_dir / "cifs"
    cif_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(args)

    dataset = "matbench"
    num_nodes_bincount = model.num_nodes_bincount[dataset]
    spacegroups_bincount = model.spacegroups_bincount[dataset]
    assert num_nodes_bincount is not None, "matbench num_nodes.pt bincount not loaded"
    if args.num_nodes_file:
        num_nodes_bincount = torch.bincount(torch.load(args.num_nodes_file, map_location="cpu"))
    mask_token_index = model.hparams.sampling.mask_token_index

    fixed, guidance = parse_conditions(args.cond, args.guidance)
    cfg_scale = guidance if guidance is not None else args.cfg_scale
    excluded = parse_elements(args.exclude) if args.exclude else None
    property_names = list(model.model.model.property_names)
    targets = resolve_targets(args.targets, fixed, property_names)
    fixed.pop("band_gap", None)
    num_elements = model.model.vocab_size

    def condition_tensors(bs, target):
        tensors = {}
        if target == target:  # not NaN: band gap is set
            tensors["band_gap"] = torch.full((bs,), float(target), device=args.device)
        for name, value in fixed.items():
            if name in ELEMENT_SET_PROPERTIES:
                multihot = torch.zeros(bs, num_elements, device=args.device)
                multihot[:, value] = 1.0
                tensors[name] = multihot
            else:
                tensors[name] = torch.full((bs,), float(value), device=args.device)
        return tensors

    def describe(name, value):
        if name in ELEMENT_SET_PROPERTIES:
            from pymatgen.core.periodic_table import Element

            return "-".join(Element.from_Z(z).symbol for z in value)
        return value

    rows = []
    sample_id = 0
    for target in targets:
        remaining = args.num_per_target
        while remaining > 0:
            bs = min(args.batch_size, remaining)
            out, batch = model.sample_and_decode(
                num_nodes_bincount=num_nodes_bincount,
                spacegroups_bincount=spacegroups_bincount,
                batch_size=bs,
                cfg_scale=cfg_scale,
                dataset_index=model.dataset_to_index[dataset],
                dataset_idx=model.dataset_to_idx[dataset],
                steps=args.steps,
                conditions=condition_tensors(bs, target),
                excluded_elements=excluded,
            )

            # Decode per-structure arrays (mirrors ZatomLitModule.sample_generation_examples)
            start_idx = 0
            for idx_in_batch, num_atom in enumerate(batch["num_atoms"].tolist()):
                atom_types = out["atom_types"].narrow(0, start_idx, num_atom).clone()
                atom_types[atom_types == 0] = 1
                atom_types[atom_types == mask_token_index] = 1
                frac_coords = out["frac_coords"].narrow(0, start_idx, num_atom)
                lengths = out["lengths_scaled"][idx_in_batch] * float(num_atom) ** (1 / 3)
                angles = torch.rad2deg(out["angles_radians"][idx_in_batch])
                start_idx += num_atom

                cif_path = cif_dir / f"gen_{sample_id:06d}.cif"
                row = {
                    "id": f"gen_{sample_id:06d}",
                    "target_bandgap": target,
                    "num_atoms": num_atom,
                    "cif": str(cif_path),
                    "decode_ok": False,
                    **{f"cond_{n}": describe(n, v) for n, v in fixed.items()},
                }
                try:
                    from pymatgen.core import Lattice, Structure

                    lengths_np = lengths.flatten().detach().cpu().numpy()
                    angles_np = angles.flatten().detach().cpu().numpy()
                    structure = Structure(
                        Lattice.from_parameters(*lengths_np, *angles_np),
                        atom_types.detach().cpu().numpy().tolist(),
                        frac_coords.detach().cpu().numpy(),
                        coords_are_cartesian=False,
                    )
                    structure.to(filename=str(cif_path))
                    row["decode_ok"] = True
                except Exception as e:  # noqa: BLE001 - garbage lattices are expected
                    print(f"Decode failed for sample {sample_id}: {e}")
                rows.append(row)
                sample_id += 1
            remaining -= bs
        print(f"Target {target} eV: generated {args.num_per_target} structures")

    import pandas as pd

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    (out_dir / "generation_meta.json").write_text(
        json.dumps(
            {
                "ckpt": os.path.abspath(args.ckpt),
                "targets": targets,
                "conditions": {n: describe(n, v) for n, v in fixed.items()},
                "excluded_elements": args.exclude,
                "num_per_target": args.num_per_target,
                "cfg_scale": cfg_scale,
                "steps": args.steps,
                "seed": args.seed,
                "architecture": args.architecture,
                "num_nodes_file": args.num_nodes_file,
            },
            indent=2,
        )
    )
    n_ok = int(manifest["decode_ok"].sum())
    print(f"\nDone: {n_ok}/{len(manifest)} structures decoded to CIF -> {out_dir}")


if __name__ == "__main__":
    main()
