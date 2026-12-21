import os, sys, numpy as np, pandas as pd
E = sys.argv[1]
SETS = ["fullft_mp20_cfg1","fullft_mp20_cfg2","fullft_mp20_cfg3","fullft_mp20_cfg5","ft_mp20_cfg3","last_cfg3","mg_cfg2"]
def fit(t, p):
    b, a = np.polyfit(t, p, 1); r = np.corrcoef(t, p)[0, 1]
    r2_id = 1 - ((p - t) ** 2).sum() / ((p - p.mean()) ** 2).sum()
    return b, a, r * r, r2_id, (abs(p - t) <= 0.3).mean()
rows = []
for s in SETS:
    for be, sub in (("ALIGNN", ""), ("MEGNet", "megnet")):
        m = pd.read_csv(os.path.join(E, s, sub, "manifest_bandgap.csv")); m = m[m.pred_bandgap.notna()]
        for subset, g in (("all relaxed", m), ("metastable", m[m.metastable.fillna(False).astype(bool)])):
            t = g.target_bandgap.values; p = g.pred_bandgap.clip(lower=0).values
            b, a, r2, r2id, w03 = fit(t, p)
            rows.append(dict(set=s, predictor=be, subset=subset, n=len(g), slope=round(b, 2), intercept=round(a, 2),
                             R2_fit=round(r2, 2), R2_vs_identity=round(r2id, 2), within_0p3=f"{100*w03:.0f}%"))
pd.set_option("display.width", 250); print(pd.DataFrame(rows).to_string(index=False))
