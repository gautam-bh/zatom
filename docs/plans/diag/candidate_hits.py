"""Count useful candidates per set: valid, unique, novel vs matbench and MP20, metastable (E_hull <= 0.1),
and predicted gap within 0.5 eV of the target and non-metallic (>= 0.1 eV).
Multi-property sets (with manifest_conditions.csv from score_conditions.py) count a hit only if it is also on
target in every other conditioned property: exact chemical system, required elements present, formation energy
within 0.1 eV/atom (ALIGNN). Energy above hull is judged by the metastable flag every hit already needs.
Usage: python candidate_hits.py $SCRATCH/zatom_eval [set ...]"""
import os, sys, pandas as pd
E = sys.argv[1]
SETS = ["fullft_mp20_cfg1","fullft_mp20_cfg2","fullft_mp20_cfg3","fullft_mp20_cfg5","fullft_mp20_cfg7",
        "ft_mp20_cfg3","mg_cfg2","mg_cfg4","fullft_mb_cfg2","fullft_mb_cfg3","fullft_mb_cfg5","last_cfg3"]
SETS = sys.argv[2:] or SETS
rows, per = [], []
for s in SETS:
    d = os.path.join(E, s)
    f = pd.read_csv(f"{d}/manifest_filtered.csv")
    mp20p = f"{d}/novelty_mp20/manifest_filtered.csv"
    mp20 = pd.read_csv(mp20p).set_index("id")["novel"] if os.path.exists(mp20p) else None
    a = pd.read_csv(f"{d}/manifest_bandgap.csv").set_index("id")
    m = pd.read_csv(f"{d}/megnet/manifest_bandgap.csv").set_index("id")["pred_bandgap"]
    a["alignn"] = a["pred_bandgap"].clip(lower=0); a["megnet"] = m.reindex(a.index).clip(lower=0)
    a["nov_mp20"] = mp20.reindex(a.index).fillna(False).astype(bool) if mp20 is not None else True
    a["meta"] = a["metastable"].fillna(False).astype(bool)
    a["okA"] = ((a.alignn - a.target_bandgap).abs() <= 0.5) & (a.alignn >= 0.1)
    a["okM"] = ((a.megnet - a.target_bandgap).abs() <= 0.5) & (a.megnet >= 0.1)
    unset = a.target_bandgap.isna()  # multi-property sets without a band gap condition
    a.loc[unset, "okA"] = True; a.loc[unset, "okM"] = True
    condp = f"{d}/manifest_conditions.csv"
    if os.path.exists(condp):  # every other conditioned property must be on target too
        c = pd.read_csv(condp).set_index("id")
        ok = c.filter(like="ok_").reindex(a.index).fillna(False).astype(bool).all(axis=1)
        a["okA"] &= ok; a["okM"] &= ok
    n = len(f); v = f.valid.sum(); u = (f.valid & f.unique).sum(); nv = len(a)
    me = a[a.meta]; mn = me[me.nov_mp20]
    rows.append(dict(set=s, gen=n, valid=v, uniq=u, novel_mb=nv, meta=len(me), meta_known_mp20=len(me)-len(mn),
                     meta_novel=len(mn), hitA=mn.okA.sum(), hitM=mn.okM.sum(), hitBoth=(mn.okA & mn.okM).sum(),
                     metaAnyNov_hitA=me.okA.sum()))
    for t, g in mn.groupby("target_bandgap", dropna=False):
        per.append(dict(set=s, target=t, gen=((f.target_bandgap == t) | (f.target_bandgap.isna() & pd.isna(t))).sum(), meta_novel=len(g),
                        hitA=g.okA.sum(), hitM=g.okM.sum(), hitBoth=(g.okA & g.okM).sum()))
pd.set_option("display.width", 250)
r = pd.DataFrame(rows); r["hitA_%gen"] = (100*r.hitA/r.gen).round(1); r["hitBoth_%gen"] = (100*r.hitBoth/r.gen).round(1)
print(r.to_string(index=False)); print()
print(pd.DataFrame(per).to_string(index=False))
