## Validity, uniqueness, novelty, stability

| set | n | valid | unique/valid | novel vs matbench | novel vs MP20 | relax converged | stable (<=0) | metastable (<=0.1) | median E_hull | S.U.N. (meta) / generated |
|---|---|---|---|---|---|---|---|---|---|---|
| base_mp20: Zatom-1-L base, MP20 sizes, uncond, no guidance | 500 | 88.2% | 98.9% | 26.1% | 5.5% | 113/114 | 15.8% | 87.7% | +0.033 | 20.0% |
| base_mb: Zatom-1-L base, matbench sizes, uncond, no guidance | 200 | 44.5% | 100.0% | 19.1% | 3.4% | 17/17 | 11.8% | 94.1% | +0.024 | 8.0% |
| ft_uncond0: fine-tuned, uncond (NaN gap), no guidance | 200 | 45.0% | 100.0% | 72.2% | 68.9% | 56/65 | 3.1% | 41.5% | +0.145 | 13.5% |
| last_uncond: fine-tuned, uncond (NaN gap), dataset-label guidance 3.0 | 200 | 44.5% | 100.0% | 71.9% | 70.8% | 55/64 | 7.8% | 40.6% | +0.127 | 13.0% |
| last_cfg1: fine-tuned, targets 0.5/4 eV, no guidance (scale 1.0) | 200 | 41.0% | 100.0% | 74.4% | 72.0% | 56/61 | 4.9% | 37.7% | +0.139 | 11.5% |
| last_cfg3: fine-tuned, targets 0.5-4 eV, guidance 3.0 | 1000 | 34.8% | 100.0% | 80.5% | 75.0% | 249/280 | 6.8% | 36.8% | +0.146 | 10.3% |
| sweep_cfg5: fine-tuned, targets 3/4 eV, guidance 5.0 | 200 | 21.5% | 97.7% | 95.2% | 92.9% | 30/40 | 2.5% | 30.0% | +0.333 | 6.0% |
| sweep_cfg7: fine-tuned, targets 3/4 eV, guidance 7.0 | 200 | 12.0% | 100.0% | 95.8% | 91.7% | 16/23 | 8.7% | 26.1% | +0.235 | 3.0% |
| sweep_cfg10: fine-tuned, targets 3/4 eV, guidance 10.0 | 200 | 10.5% | 100.0% | 95.2% | 95.2% | 8/20 | 5.0% | 15.0% | +1.088 | 1.5% |
| ft_mp20_uncond0: fine-tuned, MP20 sizes, uncond (NaN gap), no guidance | 200 | 80.0% | 100.0% | 75.6% | 65.6% | 111/121 | 6.6% | 52.1% | +0.089 | 31.5% |
| ft_mp20_cfg3: fine-tuned, MP20 sizes, targets 0.5-4 eV, guidance 3.0 | 1000 | 70.6% | 85.8% | 81.2% | 76.6% | 437/492 | 5.3% | 37.2% | +0.164 | 18.3% |
| fullft_e9_cfg3: full fine-tune + per-block/output injection, epoch 9, MP20 sizes, 4 eV, guidance 3.0 | 200 | 70.5% | 95.7% | 63.0% | 55.6% | 81/85 | 10.6% | 56.5% | +0.090 | 24.0% |
| fullft_e9_cfg1: full fine-tune + per-block/output injection, epoch 9, MP20 sizes, 4 eV, no guidance | 200 | 81.0% | 100.0% | 62.3% | 56.8% | 96/101 | 14.9% | 54.5% | +0.091 | 27.5% |
| mg_uncond: MatterGen dft_band_gap, uncond (guidance 0) | 200 | 85.0% | 100.0% | 88.2% | 87.6% | 150/150 | 20.7% | 82.0% | +0.047 | 61.5% |
| mg_cfg2: MatterGen dft_band_gap, targets 0.5-4 eV, guidance 2.0 | 1000 | 84.5% | 98.1% | 87.7% | 86.4% | 727/727 | 13.8% | 71.8% | +0.056 | 52.2% |
| mg_cfg4: MatterGen dft_band_gap, targets 3/4 eV, guidance 4.0 | 200 | 87.5% | 98.3% | 88.4% | 86.6% | 152/152 | 13.2% | 66.4% | +0.066 | 50.5% |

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
| sweep_cfg5 | 3 | 22 | 1.75 | 1.66 | 4.5% | 4.5% | 1.66 |
| sweep_cfg5 | 4 | 18 | 2.52 | 2.13 | 0.0% | 11.1% | 1.94 |
| sweep_cfg5 | all (Spearman target vs pred) | 40 | | | | | rho = 0.26 |
| sweep_cfg7 | 3 | 12 | 1.70 | 1.29 | 0.0% | 25.0% | 1.51 |
| sweep_cfg7 | 4 | 11 | 2.23 | 1.52 | 0.0% | 18.2% | 1.97 |
| sweep_cfg7 | all (Spearman target vs pred) | 23 | | | | | rho = 0.17 |
| sweep_cfg10 | 3 | 17 | 1.28 | 0.91 | 0.0% | 17.6% | 1.82 |
| sweep_cfg10 | 4 | 3 | 3.91 | 4.59 | 0.0% | 0.0% | 0.99 |
| sweep_cfg10 | all (Spearman target vs pred) | 20 | | | | | rho = 0.55 |
| ft_mp20_uncond0 | none | 121 | 0.69 | 0.11 | 49.6% | - | - |
| ft_mp20_cfg3 | 0.5 | 119 | 0.61 | 0.08 | 52.1% | 77.3% | 0.66 |
| ft_mp20_cfg3 | 1 | 97 | 1.07 | 0.71 | 26.8% | 30.9% | 0.92 |
| ft_mp20_cfg3 | 2 | 104 | 1.53 | 1.13 | 5.8% | 19.2% | 1.13 |
| ft_mp20_cfg3 | 3 | 98 | 1.82 | 1.65 | 11.2% | 21.4% | 1.57 |
| ft_mp20_cfg3 | 4 | 74 | 1.92 | 1.98 | 5.4% | 8.1% | 2.20 |
| ft_mp20_cfg3 | all (Spearman target vs pred) | 492 | | | | | rho = 0.42 |
| fullft_e9_cfg3 | 4 | 85 | 3.44 | 3.15 | 4.7% | 5.9% | 1.96 |
| fullft_e9_cfg1 | 4 | 101 | 1.78 | 1.50 | 21.8% | 9.9% | 2.38 |
| mg_uncond | none | 150 | 0.76 | 0.06 | 55.3% | - | - |
| mg_cfg2 | 0.5 | 140 | 0.84 | 0.34 | 34.3% | 67.1% | 0.77 |
| mg_cfg2 | 1 | 148 | 1.18 | 0.86 | 21.6% | 28.4% | 0.95 |
| mg_cfg2 | 2 | 155 | 1.88 | 1.80 | 9.7% | 29.7% | 1.13 |
| mg_cfg2 | 3 | 148 | 2.56 | 2.58 | 4.1% | 23.0% | 1.33 |
| mg_cfg2 | 4 | 136 | 3.43 | 3.39 | 1.5% | 18.4% | 1.62 |
| mg_cfg2 | all (Spearman target vs pred) | 727 | | | | | rho = 0.54 |
| mg_cfg4 | 3 | 82 | 2.94 | 2.91 | 0.0% | 24.4% | 1.02 |
| mg_cfg4 | 4 | 70 | 3.89 | 3.83 | 0.0% | 25.7% | 1.31 |
| mg_cfg4 | all (Spearman target vs pred) | 152 | | | | | rho = 0.29 |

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
| sweep_cfg5 | 3 | 22 | 1.88 | 1.81 | 13.6% | 22.7% | 1.49 |
| sweep_cfg5 | 4 | 18 | 2.76 | 2.57 | 5.6% | 5.6% | 1.77 |
| sweep_cfg5 | all (Spearman target vs pred) | 40 | | | | | rho = 0.26 |
| sweep_cfg7 | 3 | 12 | 2.08 | 2.33 | 0.0% | 25.0% | 1.02 |
| sweep_cfg7 | 4 | 11 | 3.13 | 3.46 | 0.0% | 18.2% | 1.31 |
| sweep_cfg7 | all (Spearman target vs pred) | 23 | | | | | rho = 0.37 |
| sweep_cfg10 | 3 | 17 | 1.62 | 1.31 | 23.5% | 23.5% | 1.63 |
| sweep_cfg10 | 4 | 3 | 3.94 | 4.12 | 0.0% | 100.0% | 0.23 |
| sweep_cfg10 | all (Spearman target vs pred) | 20 | | | | | rho = 0.57 |
| ft_mp20_uncond0 | none | 121 | 0.71 | 0.00 | 58.7% | - | - |
| ft_mp20_cfg3 | 0.5 | 119 | 0.57 | 0.00 | 64.7% | 77.3% | 0.76 |
| ft_mp20_cfg3 | 1 | 97 | 1.04 | 0.84 | 38.1% | 30.9% | 0.92 |
| ft_mp20_cfg3 | 2 | 104 | 1.50 | 1.29 | 26.0% | 17.3% | 1.17 |
| ft_mp20_cfg3 | 3 | 98 | 1.78 | 1.55 | 22.4% | 17.3% | 1.62 |
| ft_mp20_cfg3 | 4 | 74 | 2.50 | 2.56 | 17.6% | 18.9% | 1.80 |
| ft_mp20_cfg3 | all (Spearman target vs pred) | 492 | | | | | rho = 0.43 |
| fullft_e9_cfg3 | 4 | 85 | 3.39 | 3.31 | 11.8% | 12.9% | 2.04 |
| fullft_e9_cfg1 | 4 | 101 | 1.77 | 1.39 | 29.7% | 7.9% | 2.44 |
| mg_uncond | none | 150 | 0.55 | 0.00 | 65.3% | - | - |
| mg_cfg2 | 0.5 | 140 | 0.65 | 0.04 | 55.0% | 73.6% | 0.73 |
| mg_cfg2 | 1 | 148 | 0.87 | 0.43 | 45.3% | 27.0% | 0.93 |
| mg_cfg2 | 2 | 155 | 1.34 | 1.07 | 27.7% | 17.4% | 1.28 |
| mg_cfg2 | 3 | 148 | 1.99 | 1.88 | 27.0% | 13.5% | 1.75 |
| mg_cfg2 | 4 | 136 | 2.87 | 2.72 | 17.6% | 15.4% | 2.10 |
| mg_cfg2 | all (Spearman target vs pred) | 727 | | | | | rho = 0.41 |
| mg_cfg4 | 3 | 82 | 2.33 | 2.19 | 12.2% | 20.7% | 1.47 |
| mg_cfg4 | 4 | 70 | 3.27 | 3.16 | 14.3% | 14.3% | 1.91 |
| mg_cfg4 | all (Spearman target vs pred) | 152 | | | | | rho = 0.22 |

