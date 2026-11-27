## Validity, uniqueness, novelty, stability

| set | n | valid | unique/valid | novel vs matbench | novel vs MP20 | relax converged | stable (<=0) | metastable (<=0.1) | median E_hull | S.U.N. (meta) / generated |
|---|---|---|---|---|---|---|---|---|---|---|
| base_mp20: Zatom-1-L base, MP20 sizes, uncond, no guidance | 500 | 88.2% | 98.9% | 26.1% | 5.5% | 113/114 | 15.8% | 87.7% | +0.033 | 20.0% |
| base_mb: Zatom-1-L base, matbench sizes, uncond, no guidance | 200 | 44.5% | 100.0% | 19.1% | 3.4% | 17/17 | 11.8% | 94.1% | +0.024 | 8.0% |
| ft_uncond0: fine-tuned, uncond (NaN gap), no guidance | 200 | 45.0% | 100.0% | 72.2% | 68.9% | 56/65 | 3.1% | 41.5% | +0.145 | 13.5% |
| last_uncond: fine-tuned, uncond (NaN gap), dataset-label guidance 3.0 | 200 | 44.5% | 100.0% | 71.9% | 70.8% | 55/64 | 7.8% | 40.6% | +0.127 | 13.0% |
| last_cfg1: fine-tuned, targets 0.5/4 eV, no guidance (scale 1.0) | 200 | 41.0% | 100.0% | 74.4% | 72.0% | 56/61 | 4.9% | 37.7% | +0.139 | 11.5% |
| last_cfg3: fine-tuned, targets 0.5-4 eV, guidance 3.0 | 1000 | 34.8% | 100.0% | 80.5% | 75.0% | 249/280 | 6.8% | 36.8% | +0.146 | 10.3% |

Stable/metastable rates are over relaxed survivors (valid, unique, novel vs matbench); S.U.N. is over all generated structures. E_hull: CHGNet energy, no MP2020 correction.

## Band gap of relaxed survivors: ALIGNN (mp_gappbe_alignn)

| set | target (eV) | n | mean pred | median pred | metallic (<0.1 eV) | within 0.5 eV | MAE |
|---|---|---|---|---|---|---|---|
| base_mp20 | none | 114 | 0.87 | 0.16 | 48.2% | - | - |
| base_mb | none | 17 | 0.92 | 0.01 | 52.9% | - | - |
| ft_uncond0 | none | 65 | 0.90 | 0.16 | 43.1% | - | - |
| last_uncond | none | 64 | 0.68 | 0.15 | 45.3% | - | - |
| last_cfg1 | 0.5 | 31 | 0.43 | 0.10 | 51.6% | 80.6% | 0.55 |
| last_cfg1 | 4 | 30 | 1.25 | 0.74 | 20.0% | 3.3% | 2.75 |
| last_cfg1 | all (Spearman target vs pred) | 61 | | | | | rho = 0.36 |
| last_cfg3 | 0.5 | 61 | 0.47 | 0.15 | 45.9% | 82.0% | 0.52 |
| last_cfg3 | 1 | 60 | 1.14 | 0.83 | 23.3% | 31.7% | 0.88 |
| last_cfg3 | 2 | 57 | 1.35 | 1.25 | 17.5% | 22.8% | 1.18 |
| last_cfg3 | 3 | 50 | 1.48 | 0.99 | 14.0% | 16.0% | 1.82 |
| last_cfg3 | 4 | 52 | 2.21 | 2.03 | 5.8% | 13.5% | 2.08 |
| last_cfg3 | all (Spearman target vs pred) | 280 | | | | | rho = 0.40 |

## Band gap of relaxed survivors: MEGNet (MP-2019.4.1 mfi, PBE)

| set | target (eV) | n | mean pred | median pred | metallic (<0.1 eV) | within 0.5 eV | MAE |
|---|---|---|---|---|---|---|---|
| base_mp20 | none | 114 | 0.67 | 0.00 | 63.2% | - | - |
| base_mb | none | 17 | 0.51 | 0.00 | 82.4% | - | - |
| ft_uncond0 | none | 65 | 0.93 | 0.07 | 55.4% | - | - |
| last_uncond | none | 64 | 0.64 | 0.00 | 60.9% | - | - |
| last_cfg1 | 0.5 | 31 | 0.23 | 0.00 | 83.9% | 90.3% | 0.58 |
| last_cfg1 | 4 | 30 | 0.97 | 0.06 | 53.3% | 3.3% | 3.08 |
| last_cfg1 | all (Spearman target vs pred) | 61 | | | | | rho = 0.35 |
| last_cfg3 | 0.5 | 61 | 0.62 | 0.00 | 62.3% | 70.5% | 0.76 |
| last_cfg3 | 1 | 60 | 0.97 | 0.40 | 46.7% | 16.7% | 1.05 |
| last_cfg3 | 2 | 57 | 1.44 | 1.17 | 29.8% | 14.0% | 1.34 |
| last_cfg3 | 3 | 50 | 1.41 | 1.04 | 26.0% | 18.0% | 1.77 |
| last_cfg3 | 4 | 52 | 2.24 | 2.26 | 17.3% | 9.6% | 2.05 |
| last_cfg3 | all (Spearman target vs pred) | 280 | | | | | rho = 0.37 |

