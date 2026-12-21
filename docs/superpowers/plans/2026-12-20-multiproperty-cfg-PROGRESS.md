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
Task 2: complete (commits 9753120..fdbbaf6, tests: shifter --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1 --env=PROJECT_ROOT=/global/u1/g/gautama/projects/zatom python -m pytest tests/predeploy -q -p no:cacheprovider → ============ 72 passed, 2 skipped, 1 warning in 1027.97s (0:17:07) =============)
Task 2: Ruling: the Task 2 ledger range shows 9753120..fdbbaf6 because the suite was rerun after later commits; Task 2's own commit is 8c6b02b — cost if wrong: none (git log is the record)
Task 3: Ruling: band_gap for MP20 samples comes from props, matbench keeps its y path, merged with torch.where; band-gap-only models skip the new keys entirely — keeps fullft behaviour bit-identical — cost if wrong: none found
Task 5: Ruling: forward_with_cfg now always combines K copies as a weighted sum (default [s, 1-s]); bitwise this differs from the old uncond + s(cond - uncond) by float rounding only (test asserts 1e-4) — cost if wrong: tiny numeric drift vs old samples
Task 5: Ruling: tests set model.max_num_nodes = 8 in the fixture (normally set on the first training forward) — cost if wrong: none (test-only)
Task 3: complete (commits 9753120..ad12f21, tests: shifter --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1 --env=PROJECT_ROOT=/global/u1/g/gautama/projects/zatom python -m pytest tests/predeploy/test_t1_property_labels.py -q -p no:cacheprovider → =================== 8 passed, 1 warning in 92.84s (0:01:32) ====================)
Task 4: complete (commits 824508a..ad12f21, tests: shifter --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1 --env=PROJECT_ROOT=/global/u1/g/gautama/projects/zatom --env=PYTHONPATH=/global/u1/g/gautama/projects/zatom python scripts/multiprop/mp20_label_stats.py → formation_energy_per_atom: shift -1.2198 scale 1.0294)
Task 6: Ruling: trunk tests keep building the five properties from overrides instead of switching to experiment=multiprop; the config itself is covered by test_t1_multiprop_config.py — cost if wrong: none (both paths tested)
Task 7: Ruling: manifest keeps `target_bandgap` for band gap (the brief's Expected says a `band_gap` column); other set properties are `cond_<name>` columns — every downstream script already reads target_bandgap — cost if wrong: one column rename
Task 7: Ruling: the cond_* columns are assumed to survive sun_filter/relax/ehull the way target_bandgap does (whole-row copies); not run end to end until a multiprop checkpoint exists — cost if wrong: the conditions stage is skipped for that set (it only runs when cond_ columns are present)
Task 7: Ruling: added tests/predeploy/test_t1_score_conditions.py (4 tests) for score_conditions.py, which the brief gave no test for — cost if wrong: none
Task 5: Ruling: the first Task 5 suite run failed only test_t1_8_two_rank_ddp_trains (timeout) and test_t1_8_dead_rank_fails_fast (382 s) while a login-node training smoke ran alongside at load avg ~45; both pass alone (2 passed, 400 s) and passed in the Task 2 suite — recorded on predeploy.sh's full run instead — cost if wrong: a real DDP regression masked (predeploy.sh reruns them)
Task 8: Login smoke (1 GPU, batch 1, 4 steps, from CFS epoch-9 ckpt): EXIT 0; val_matbench/loss 0.5166 and val_mp20/loss logged; 0-2/0-4/last/multiprop-epoch@0-step@{2,4} written; test loop ran; peak 13.8 GiB at batch 1
Task 8: Resume: rerun with max_steps=8 restored from ckpts/0-4.ckpt (not epoch 9), then CUDA OOM — another user's job held 34 GiB of the shared 40 GiB login GPU; continuation to step 8 not yet seen
Task 8: Ruling: Step 3's batch-8 memory comparison (vs fullft 64.6 GiB) can't be measured on the 40 GiB shared login GPU; the sbatch smoke (smoke_multiprop.sh) records it — cost if wrong: smoke run OOMs on the 80 GiB node and is resubmitted at a smaller batch
Final review: fresh reviewer (opus) on 022e7cd..6794d08 — 1 Critical, 4 Important, 8 Minor
Final: fixed CLI conditioned band gap on multiprop models even when unset (Critical) — test_band_gap_unset_on_multiprop_model_means_unconditioned, test_band_gap_targets RED→GREEN; candidate_hits treats NaN target_bandgap as no band gap criterion (hit counts on existing sets unchanged)
Final: fixed unknown condition names silently ignored via sample_and_decode — test_condition_the_model_does_not_have_raises, test_band_gap_only_model_rejects_other_conditions RED→GREEN
Final: fixed PyG collate KeyError when MP20 (props) mixes with QM9/OMol25/MPtrj (no props) — test_qm9_sample_collates_with_mp20_labels RED→GREEN; OMol25/MPtrj get nan_props_transform (no local data to test)
Final: fixed load guard exempting band gap modules — required_pretrained_properties: [band_gap] in multiprop.yaml; test_checkpoint_without_band_gap_weights_is_refused, test_config_requires_band_gap_from_the_checkpoint RED→GREEN
Final: Ruling: Important #3 (independent p=0.1 dropout rarely yields single-property states, e.g. band-gap-only ~0.65% of matbench samples) is a training-design choice the spec fixed — taken to the user before the 11 h run — cost if wrong: shared-mode single-property queries are off-distribution
Final: minor (deferred): CLI missing-key filter "_embedder." also matches dataset/spacegroup embedders
Final: minor (deferred): scalar shift/scale not stored in the checkpoint (YAML only)
Final: minor (deferred): required ⊄ chemical-system warning only in the CLI, not the sampler
Final: minor (deferred): elements Z >= 100 accepted by parse_elements then IndexError
Final: minor (deferred): missing MP20 all.csv only warns
Final: minor (deferred): reserved property names (dataset/spacegroup) not rejected
Final: minor (deferred): resume to step 8 not seen end to end (login GPU OOM from another user's job)
Final: minor (deferred): required_elements redrawn each validation pass adds noise to val loss
Task 5: complete (commits up to c1254f4, tests: bash scripts/perlmutter/predeploy.sh → 120 passed, 2 skipped; .predeploy_ok = c1254f4)
Task 6: complete (commits up to c1254f4, tests: bash scripts/perlmutter/predeploy.sh → 120 passed, 2 skipped; .predeploy_ok = c1254f4)
Task 7: complete (commits up to c1254f4, tests: bash scripts/perlmutter/predeploy.sh → 120 passed, 2 skipped; .predeploy_ok = c1254f4)
Task 8: complete (commits up to c1254f4, tests: bash scripts/perlmutter/predeploy.sh → 120 passed, 2 skipped; .predeploy_ok = c1254f4)
Task 8: resume retry restored from 0-4.ckpt again, OOM again (shared login GPU); continuation to step 8 left to the sbatch smoke
Final: user decision 2026-12-21 resolves Important #3: dropout 0.3 for band_gap/e_above_hull/formation_energy_per_atom, 0.5 for chemical_system/required_elements (user wrote '0.3 for those 2, 0.5 for the other' after agreeing to this recommendation; read as the recommendation) — test_dropout_rates, test_band_gap_only_state_is_common RED→GREEN
