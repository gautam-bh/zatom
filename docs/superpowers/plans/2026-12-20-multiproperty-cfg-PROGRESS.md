# SDD ledger — plan: docs/superpowers/plans/2026-12-20-multiproperty-cfg.md
Spec: docs/superpowers/specs/2026-12-20-multiproperty-cfg-design.md
Ruling: mirror this ledger to docs/superpowers/plans/2026-12-20-multiproperty-cfg-PROGRESS.md and push after every task — user asked for pushed progress in case the session drops; the workspace dir is git-ignored — cost if wrong: one extra docs file
Pre-flight:
- T1->T2: T2 consumes ScalarPropertyEmbedder/ElementSetEmbedder forward(x, train, force_uncond, drop_mask) and is_null — consistent.
- T2->T5: T5 needs property_names and per-copy dataset-token nulling; T2 forward takes dataset_idx from feats, so nulling per copy happens in tft.sample by zeroing dataset_idx/spacegroup in ∅ copies — consistent.
- T3->T5/T7: element multi-hot index = Z, width max_num_elements(100); mask_token_index = 100 (= max_num_elements) lies outside 0..99 — multihot must ignore it — consistent with T3 test.
- T4->T6: stats feed config — consistent.
- T2 test references experiment=multiprop created in T6 — plan says build module directly until then — consistent.
Task 0: complete (commits 8364699..022e7cd, tests: shifter --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1 --env=PROJECT_ROOT=/global/u1/g/gautama/projects/zatom python -m pytest tests/predeploy/test_t1_fullft.py -q -p no:cacheprovider → =================== 8 passed, 1 warning in 95.08s (0:01:35) ====================)
Task 1: complete (commits 16fe010..9b2e108, tests: shifter --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1 --env=PROJECT_ROOT=/global/u1/g/gautama/projects/zatom python -m pytest tests/predeploy/test_t1_property_embedders.py tests/predeploy/test_t1_fullft.py -q -p no:cacheprovider → =================== 15 passed, 1 warning in 83.85s (0:01:23) ===================)
