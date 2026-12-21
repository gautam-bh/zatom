"""Collect the band gap eval pipeline's outputs for every sample set into markdown tables.

Each set is a directory written by scripts/eval_bandgap/* (stage1 manifest.csv ... stage5
manifest_bandgap.csv). Missing stages are shown as "-". Run in any env with pandas:

    python docs/plans/diag/eval_summary.py $SCRATCH/zatom_eval > docs/plans/diag/eval_summary.md
"""

import json
import os
import sys

import pandas as pd

ROOT = sys.argv[1]
SETS = [  # (dir, description)
    ("base_mp20", "Zatom-1-L base, MP20 sizes, uncond, no guidance"),
    ("base_mb", "Zatom-1-L base, matbench sizes, uncond, no guidance"),
    ("ft_uncond0", "fine-tuned, uncond (NaN gap), no guidance"),
    ("last_uncond", "fine-tuned, uncond (NaN gap), dataset-label guidance 3.0"),
    ("last_cfg1", "fine-tuned, targets 0.5/4 eV, no guidance (scale 1.0)"),
    ("last_cfg3", "fine-tuned, targets 0.5-4 eV, guidance 3.0"),
    ("sweep_cfg5", "fine-tuned, targets 3/4 eV, guidance 5.0"),
    ("sweep_cfg7", "fine-tuned, targets 3/4 eV, guidance 7.0"),
    ("sweep_cfg10", "fine-tuned, targets 3/4 eV, guidance 10.0"),
    ("ft_mp20_uncond0", "fine-tuned, MP20 sizes, uncond (NaN gap), no guidance"),
    ("ft_mp20_cfg3", "fine-tuned, MP20 sizes, targets 0.5-4 eV, guidance 3.0"),
    ("fullft_e9_cfg3", "full fine-tune + per-block/output injection, epoch 9, MP20 sizes, 4 eV, guidance 3.0"),
    ("fullft_e9_cfg1", "full fine-tune + per-block/output injection, epoch 9, MP20 sizes, 4 eV, no guidance"),
    ("fullft_mp20_cfg3", "full fine-tune, best (epoch 9), MP20 sizes, targets 0.5-4 eV, guidance 3.0"),
    ("fullft_mp20_cfg2", "full fine-tune, best (epoch 9), MP20 sizes, targets 0.5-4 eV, guidance 2.0"),
    ("fullft_mp20_uncond0", "full fine-tune, best (epoch 9), MP20 sizes, uncond (NaN gap), no guidance"),
    ("fullft_mb_cfg3", "full fine-tune, best (epoch 9), matbench sizes, 4 eV, guidance 3.0"),
    ("fullft_mp20_cfg1", "full fine-tune, best (epoch 9), MP20 sizes, targets 0.5-4 eV, no guidance (1.0)"),
    ("fullft_mp20_cfg5", "full fine-tune, best (epoch 9), MP20 sizes, targets 0.5-4 eV, guidance 5.0"),
    ("fullft_mp20_cfg7", "full fine-tune, best (epoch 9), MP20 sizes, targets 3/4 eV, guidance 7.0"),
    ("fullft_mb_cfg2", "full fine-tune, best (epoch 9), matbench sizes, 4 eV, guidance 2.0"),
    ("fullft_mb_cfg5", "full fine-tune, best (epoch 9), matbench sizes, 4 eV, guidance 5.0"),
    ("mg_uncond", "MatterGen dft_band_gap, uncond (guidance 0)"),
    ("mg_cfg2", "MatterGen dft_band_gap, targets 0.5-4 eV, guidance 2.0"),
    ("mg_cfg4", "MatterGen dft_band_gap, targets 3/4 eV, guidance 4.0"),
    ("mg_mb_cfg2", "MatterGen dft_band_gap, matbench sizes, 4 eV, guidance 2.0"),
]


def load_json(*parts):
    path = os.path.join(ROOT, *parts)
    return json.load(open(path)) if os.path.exists(path) else None


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def main():
    print("## Validity, uniqueness, novelty, stability\n")
    print("| set | n | valid | unique/valid | novel vs matbench | novel vs MP20 | relax converged "
          "| stable (<=0) | metastable (<=0.1) | median E_hull | S.U.N. (meta) / generated |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for d, desc in SETS:
        sun = load_json(d, "sun_filter_summary.json")
        if sun is None:
            continue
        mp20 = load_json(d, "novelty_mp20", "sun_filter_summary.json")
        relax = load_json(d, "mlff_relax_summary.json")
        eh = load_json(d, "ehull_summary.json")
        med = "-"
        if os.path.exists(os.path.join(ROOT, d, "manifest_ehull.csv")):
            m = pd.read_csv(os.path.join(ROOT, d, "manifest_ehull.csv"))
            med = f"{m['e_above_hull_per_atom'].median():+.3f}"
        conv = f"{relax['n_converged']}/{relax['n_relaxed']}" if relax else "-"
        print(f"| {d}: {desc} | {sun['n_generated']} | {pct(sun['valid_rate'])} "
              f"| {pct(sun['unique_rate_among_valid'])} | {pct(sun['novel_rate_among_unique'])} "
              f"| {pct(mp20['novel_rate_among_unique']) if mp20 else '-'} | {conv} "
              f"| {pct(eh['stable_rate']) if eh else '-'} | {pct(eh['metastable_rate']) if eh else '-'} "
              f"| {med} | {pct(eh.get('sun_rate_metastable')) if eh else '-'} |")
    print("\nStable/metastable rates are over relaxed survivors (valid, unique, novel vs matbench); "
          "S.U.N. is over all generated structures. E_hull: CHGNet energy, no MP2020 correction.\n")

    for backend, sub in (("ALIGNN (mp_gappbe_alignn)", ""), ("MEGNet (MP-2019.4.1 mfi, PBE)", "megnet")):
        print(f"## Band gap of relaxed survivors: {backend}\n")
        print("| set | target (eV) | n | mean pred | median pred | metallic (<0.1 eV) "
              "| within 0.5 eV | MAE |")
        print("|---|---|---|---|---|---|---|---|")
        for d, _ in SETS:
            path = os.path.join(ROOT, d, sub, "manifest_bandgap.csv")
            if not os.path.exists(path):
                continue
            m = pd.read_csv(path)
            m = m[m["pred_bandgap"].notna()].copy()
            m["p"] = m["pred_bandgap"].clip(lower=0)
            m["tgt"] = m["target_bandgap"].fillna(-1)
            for t, g in m.groupby("tgt"):
                err = (g["p"] - g["target_bandgap"]).abs()
                tl = "none" if t < 0 else f"{t:g}"
                print(f"| {d} | {tl} | {len(g)} | {g['p'].mean():.2f} | {g['p'].median():.2f} "
                      f"| {pct((g['p'] < 0.1).mean())} | {pct((err <= 0.5).mean()) if t >= 0 else '-'} "
                      f"| {err.mean():.2f} |" if t >= 0 else
                      f"| {d} | {tl} | {len(g)} | {g['p'].mean():.2f} | {g['p'].median():.2f} "
                      f"| {pct((g['p'] < 0.1).mean())} | - | - |")
            if m["target_bandgap"].nunique() > 1:
                rho = m["target_bandgap"].corr(m["p"], method="spearman")
                print(f"| {d} | all (Spearman target vs pred) | {len(m)} | | | | | rho = {rho:.2f} |")
        print()


if __name__ == "__main__":
    main()
