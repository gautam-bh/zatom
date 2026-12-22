# GRPO Stability Fine-Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** GRPO fine-tuning of the multi-property Zatom checkpoint with a stability-dominated reward, as one resumable ~11 h overrun run whose output the existing eval can score.

**Architecture:**
- A `zatom/rl/` package holds pure pieces: reward, conditions, policy log-probs, GRPO loss.
- `scripts/rl/` holds the scoring workers, which run as persistent subprocesses in their own
  environments, and the DDP trainer.
- Rollouts use a Gaussian SDE for the continuous modalities and the existing discrete jump for
  atom types. The eval sampler is untouched.

**Tech Stack:** PyTorch, TensorDict, Lightning checkpoint format, pymatgen (StructureMatcher, PhaseDiagram), CHGNet, ALIGNN, MEGNet (matgl), Slurm/shifter.

**Spec:** docs/superpowers/specs/2026-12-22-grpo-stability-design.md

## Global Constraints

- Work only in the worktree `/global/u1/g/gautama/projects/zatom-rl` (branch `rl-grpo`). Never commit to `/global/u1/g/gautama/projects/zatom` while a job from it is queued.
- Reward: `R = valid · S(e) · (0.25 + 0.75·C) · N`, with N = 0.65 if the structure matches MP20 or duplicates one in the iteration, else 1.
- S = sigmoid((0.1 − max(e,0))/0.03) / sigmoid(0.1/0.03), clamped to [0.02, 1]. This gives ≈1.00 / 0.87 / 0.52 / 0.17 / 0.02 at e = 0 / 0.05 / 0.1 / 0.15 / 0.3.
- Relaxation-displacement factor on S: max(0.5, exp(−rms_dist/0.5)).
- Condition scores:
  - band gap: min over ALIGNN and MEGNet of a Gaussian with σ = 0.5;
  - formation energy: Gaussian with σ = 0.2;
  - chemical system: 1 if exact, else 0.5·Jaccard;
  - required elements: fraction present;
  - e_above_hull target > 0: Gaussian with σ = 0.05, in C;
  - e_above_hull target 0: carried by S.
- GRPO advantages: (R − mean)/(std + 1e-4) within each group. Clip 0.2, β = 0.04. Start with P = 32, G = 8, Adam lr 1e-6 to 1e-5.
- Rollout SDE: `x ← x + [v + ½σ²·score]·Δt + σ√Δt·ε`, with σ_t = a·sqrt((1−t)/t), zero noise for t ≥ 0.9, and a ≈ 0.7 (Task 8 sets it). score = (t·v − x)/(1 − t), v = (x̂₁ − x)/(1 − t).
- Guidance per group: shared, drawn from {1, 2, 3, 5}. About 25% of multi-property groups use per-property guidance instead.
- About 20% of condition sets are empty (unconditional).
- Every sbatch needs the user's approval. Overrun, `--time-min=01:00:00`, requeue, pre-deploy gate.

## Review Focus

1. Re-scoring a stored rollout under unchanged weights must reproduce the stored log-prob exactly (ratio = 1). Padding atoms, guidance copies and deterministic late steps must not contribute.
2. Fractional-coordinate wrap: noise or the minimum-image difference must not produce huge log-probs when coordinates cross 0 or 1.
3. Relaxation failures, NaN energies and elements missing from the hull must give valid = 0, not crash or NaN the batch.
4. Resume mid-iteration after preemption: no double-counted iteration, and the optimizer and RNG are restored.
5. The exported checkpoint loads in `generate_conditional.py` exactly like epoch 13, with no missing or extra keys.

---

### Task 0: Worktree setup

- [ ] Symlink `data` and `checkpoints` from the main checkout into the worktree. They are untracked, so add nothing to git. Then run `bash scripts/perlmutter/predeploy.sh` on a quiet login node (check `/proc/loadavg`; login05 has been quiet). Expected: all pass, `.predeploy_ok` = HEAD.

### Task 1: Reward functions

**Files:** Create `zatom/rl/__init__.py`, `zatom/rl/reward.py`. Test: `tests/predeploy/test_t1_rl_reward.py`.

**Interfaces — Produces** (`numpy` arrays in, arrays out; torch-free so the scoring side can use it):
- `stability_score(ehull: np.ndarray, rms_dist: np.ndarray | None = None) -> np.ndarray`
- `gauss(pred, target, sigma) -> np.ndarray`
- `condition_score(pred: dict[str, np.ndarray], cond: dict[str, np.ndarray]) -> np.ndarray`
  - `pred` keys: `ehull`, `bg_alignn`, `bg_megnet`, `eform_alignn`, `chemsys_exact` (bool), `chemsys_jaccard`, `required_frac`.
  - `cond` values: per-structure arrays, NaN = not requested. Chemical-system and required-element conditions are requested where `chemsys_exact` / `required_frac` are not NaN.
- `combine(valid: np.ndarray, S: np.ndarray, C: np.ndarray, known_or_dup: np.ndarray, floor=0.25, novelty_factor=0.65) -> np.ndarray`

- [ ] Write tests:
  - S at e = [−0.1, 0, 0.05, 0.1, 0.15, 0.3] ≈ [1, 1, 0.87, 0.52, 0.17, 0.02] (atol 0.01);
  - the rms factor at rms = 0 / 0.5 / 5 gives 1 / e⁻¹ / 0.5;
  - band gap uses the min of the two predictors;
  - an unrequested condition gives C = 1;
  - chemical system exact gives 1, a mismatch gives 0.5·Jaccard;
  - e_above_hull target 0.05 scored in C, target 0 not;
  - `combine`: invalid → 0; stable and off-target → 0.25; known → ×0.65;
  - NaN ehull with valid=False → 0, and never NaN.
- [ ] Run and watch them fail (module missing). Implement. Run: pass. Commit and push.

### Task 2: Condition sampler

**Files:** Create `zatom/rl/conditions.py`. Test: `tests/predeploy/test_t1_rl_conditions.py`.

**Interfaces — Produces:**
- `load_mp20_labels(csv_path="data/mp_20/raw/all.csv") -> pd.DataFrame`. Columns: band_gap, e_above_hull, formation_energy_per_atom, elements (list of symbols).
- `ConditionSet(dataclass)`: `values: dict[str, float | list[str]]` (only requested properties), `guidance: float | dict[str, float]`.
- `sample_condition_sets(labels, P, rng: np.random.Generator, p_empty=0.2, scales=(1,2,3,5), p_per_property=0.25) -> list[ConditionSet]`. For each set: pick a random row, keep a random non-empty subset of the five properties, or none with probability p_empty. `chemical_system` = the row's element set; `required_elements` = a random non-empty subset of it.
- `to_condition_tensors(sets: list[ConditionSet], G: int, property_names, device) -> dict[str, Tensor]`. Each set is repeated G times. NaN / zero multi-hot where a property isn't requested. Same layout as `TFT.sample(conditions=...)`.

- [ ] Write tests:
  - empty fraction ≈ 0.2 over 2000 draws with a fixed seed;
  - required ⊆ chemical system when both are present;
  - values come from one row (band gap equals that row's value);
  - per-property guidance only for sets with ≥ 2 properties, keys equal the requested properties;
  - tensor shapes (P·G,) and (P·G, vocab), with NaN and zeros for unrequested.
- [ ] Fail, implement, pass. Commit and push.

### Task 3: Shared sampling-batch builder

**Files:** Modify `zatom/models/zatom.py` (split `sample_and_decode`). Test: `tests/predeploy/test_t1_rl_batch.py`.

**Interfaces — Produces:**
- `Zatom.build_sampling_batch(num_nodes_bincount, spacegroups_bincount, batch_size, dataset_index=0, dataset_idx=0, sample_lengths=None) -> tuple[TensorDict, Tensor, Tensor]` returns `(dense_batch, token_mask, sample_lengths)`. This is the code currently inline in `sample_and_decode` up to and including `dense_batch`. `sample_and_decode` calls it.
- `Zatom.decode_samples(sampled_x_1, token_mask, sample_lengths) -> (out, batch)`: the existing post-processing, split out the same way.

- [ ] Test: with seeds fixed, `sample_and_decode` gives identical output before and after the split. Record the output first (small model fixture as in `test_t1_guidance.py`), then refactor. Also: `build_sampling_batch(sample_lengths=given)` uses the given lengths. Fail (method missing), implement, pass. Full suite green. Commit and push.

### Task 4: Policy — rollout and re-scoring

**Files:** Create `zatom/rl/policy.py`; small hooks in `tft.py` only if needed (prefer calling `TFT._call_model` directly). Test: `tests/predeploy/test_t1_rl_policy.py`.

**Interfaces — Produces:**
- `Rollout(dataclass)`: per step k: `x_t` (TensorDict, copy-0 state, CPU), `x_next`, `t`, `dt`, `logp_old` (B,), `stochastic` (bool per step). Plus `x_1` features, the guidance plan (`cfg_weights`, copies), `token_mask` and the final state.
- `rollout(tft, batch, conditions, cfg_scale, steps=100, a=0.7, cutoff=0.9) -> Rollout`. Under `no_grad`. It builds copies exactly as `TFT.sample` does (factor the copy construction into a shared helper, and test that `sample` is unchanged).
  - Continuous modalities: SDE step as in Global Constraints.
  - `frac_coords`: difference uses the minimum image; the state is not wrapped (same as eval).
  - Atom types: `DiscreteInterpolant` step probs, sample, logp = log prob of the drawn state.
  - `pos` (inert for crystals, pos_loss = 0): deterministic step, excluded from logp. Assert it is inert: the predictions for other modalities don't depend on it, or document if they do.
  - logp sums over real atoms (token_mask) and over modalities.
- `step_logprob(tft, rollout, k, ref: bool=False) -> (logp: Tensor[B], kl_terms)`. Recomputes the guided prediction for step k with gradients, then the log-prob of the stored `x_next`.
- `kl_step(mean_new, mean_ref, std, probs_new, probs_ref, x_next) -> Tensor[B]`: Gaussian closed form plus categorical KL.

- [ ] Tests:
  - (a) `step_logprob` under the same weights equals `logp_old` (atol 1e-4) for stochastic steps, with guidance on (shared and per-property);
  - (b) gradients are non-zero on model params, and zero contribution from padded atoms (perturb padded coordinates → same logp);
  - (c) a frac coordinate crossing 1.0 gives a finite, small logp change (minimum image);
  - (d) deterministic steps (t ≥ cutoff) are flagged and excluded;
  - (e) `TFT.sample` output unchanged after the copy-construction refactor (seeded comparison).
- [ ] Fail, implement, pass. Full suite green. Commit and push.

### Task 5: GRPO loss

**Files:** Create `zatom/rl/grpo.py`. Test: `tests/predeploy/test_t1_rl_grpo.py`.

**Interfaces — Produces:**
- `group_advantages(R: Tensor, group_ids: Tensor, eps=1e-4) -> Tensor`
- `grpo_step_loss(logp_new, logp_old, A, kl, clip=0.2, beta=0.04) -> (loss, stats: dict)`. Stats: clip_frac, approx_kl, ratio_mean.

- [ ] Tests:
  - advantages zero-mean, unit-std per group; a constant group → 0;
  - at logp_new == logp_old, loss = −mean(A) + β·mean(kl);
  - the clip engages when the ratio exceeds 1.2 for A > 0 (gradient zero), hand-computed;
  - clip_frac is correct.
- [ ] Fail, implement, pass. Commit and push.

### Task 6: Reward scoring workers

**Files:** Create `scripts/rl/score_worker.py` (backends: `structure` in the zatom image, `alignn` in alignn1, `megnet` in matgl1) and `zatom/rl/scoring.py` (client: starts workers, sends requests, gathers). Test: `tests/predeploy/test_t1_rl_scoring.py`.

**Protocol:**
- A worker loops on `<dir>/req_<n>.json` (a list of `{id, cif_path, cond}`), writes `<dir>/resp_<n>.json` atomically (tmp then rename), and exits on `<dir>/stop`. Models load once.
- `structure` backend, per id:
  - decode;
  - validity: `sun_filter.smact_validity` + `structural_validity`;
  - MP20 match: StructureMatcher against `load_reference_by_formula` on `data/mp_20/processed/mp20.pt`;
  - CHGNet relaxation, capped at `--max-steps` (default 150);
  - e_above_hull via the same PPD and MP2020 correction as `compute_ehull.py` (import its helpers);
  - rms_dist, chemsys_exact, chemsys_jaccard, required_frac;
  - writes the relaxed CIF.
- `alignn` backend: band gap and formation energy on the relaxed CIF.
- `megnet` backend: band gap.
- Any exception gives `valid=false` with the error string; never crash the loop.

**Interfaces — Produces:**
- `Scorer(workdir, gpu, backends=("structure","alignn","megnet"))`, with `.score(items: list[dict]) -> pd.DataFrame` and `.close()`.
- Within-iteration duplicates: the client marks later duplicates with StructureMatcher, grouped by reduced formula.

- [ ] Tests (login node, real envs):
  - NaCl rock salt: valid, matches MP20 (known), e_above_hull ≈ 0 (< 0.05), ALIGNN formation energy ≈ −2.1;
  - a garbage structure (atoms 0.1 Å apart): valid=false, no crash;
  - a duplicate pair is flagged;
  - the worker survives a bad CIF and answers the next request;
  - `stop` ends it.
- [ ] Fail, implement, pass. Commit and push.

### Task 7: Trainer

**Files:** Create `scripts/rl/train_grpo.py`, `configs/rl/grpo_multiprop.yaml` (plain YAML via OmegaConf). Test: `tests/predeploy/test_t1_rl_trainer.py`.

**Behaviour:**
- `torchrun` with 4 ranks.
- Load the epoch-13 Lightning checkpoint via `Zatom.load_from_checkpoint`, as `generate_conditional.build_model` does. Policy = `model.model` (TFT) in train mode with dropout off; reference = a frozen deepcopy.
- Per iteration:
  - rank r takes groups r::world;
  - roll out (grouped by guidance setting so each `rollout` call has one cfg_scale);
  - decode to CIFs, score with its own `Scorer`, all-gather rewards;
  - advantages per group;
  - E update epochs over its rollouts, each sampling `n_train_steps` stochastic steps per trajectory; DDP all-reduce;
  - then log and checkpoint.
- Checkpoint: write `rl_state.pt` (policy state_dict, optimizer, iteration, RNG states of torch/cuda/numpy/python, config) atomically every iteration to `$CKPT_DIR`. Resume if present.
- Metrics JSONL: iteration, mean R, mean S, metastable rate (e < 0.1), stable rate, ok rates per condition, valid, novel and unique rates, KL, clip_frac, timings.
- Every N iterations: a probe of 64 structures with the eval sampler (`TFT.sample`), scored the same way, logged as `probe_*`.
- Stops at `max_time` (default 10.5 h of training wall time, accumulated across restarts in the state) or `max_iters`.

- [ ] Tests (CPU or login GPU, small fixture model, a stub scorer returning rewards from a formula on atom counts):
  - (a) one iteration runs and changes weights;
  - (b) with a stub reward favouring fewer atoms, mean reward rises over 5 iterations on a tiny model (sanity of sign);
  - (c) kill after iteration 2, restart: resumes at 3 with identical optimizer state and accumulated time;
  - (d) a NaN reward row is dropped from advantages, with no NaN loss.
- [ ] Fail, implement, pass. Commit and push.

### Task 8: Pre-flight — SDE vs eval sampler

- [ ] Script `scripts/rl/sde_preflight.py`: on epoch 13, generate 200 structures with the eval sampler and 200 with the rollout SDE at a ∈ {0.3, 0.7, 1.0}. Run the structure scorer (capped relaxation). Report valid, metastable and novel rates. Pick the largest a whose valid and metastable rates are within ~5 points of the eval sampler. Record it in the config and the ledger. Run on the login GPU, or ask the user for a short sbatch if the GPU is busy.

### Task 9: Launchers, export, eval generalisation

**Files:**
- Create `scripts/perlmutter/regular/grpo_multiprop.sh`, a copy of the multiprop launcher pattern: overrun, 1 node / 4 GPUs, `--time=18:00:00 --time-min=01:00:00 --requeue --signal=B:USR1@180`, gate, `run_with_timeout_requeue`, `load_or_save_run_identity`.
- Create `scripts/rl/export_checkpoint.py`.
- Modify `scripts/perlmutter/regular/eval_multiprop.sh` and `scripts/eval_bandgap/multiprop_eval_sets.sh`.

**Interfaces — Produces:**
- `export_checkpoint.py <rl_state.pt> --base <epoch13.ckpt> --out <rl.ckpt>`: copies the base checkpoint and replaces `state_dict` entries under `model.` with the policy weights. Keys must match exactly.
- `eval_multiprop.sh`: a second form `--ckpt <file>` that skips the best-checkpoint lookup. `BEST` and the set prefix come from env (`EVAL_TAG`, default as now).
- New eval sets:
  - `mp_uncond` (guidance 0, no conditions, 1000);
  - `mp_bg_cfg2` is handled by the existing pattern as the untested-scale check.

- [ ] Tests:
  - export round-trip: loads via `Zatom.load_from_checkpoint`, weights equal the policy's, no missing or unexpected keys;
  - DRY_RUN for `mp_uncond`, plus `EVAL_TAG` routing to separate set dirs and the BEST path;
  - launcher env/arg checks as in `test_t0_*`.
- [ ] Fail, implement, pass. Full predeploy green. Commit and push.

### Task 10: End-to-end on the login GPU, review, hand-off

- [ ] Run `train_grpo.py` with world size 1, P = 4, G = 4, 2 iterations, real scorers, on the login GPU (or ask for a short sbatch). Expected: both iterations complete, metrics logged, checkpoint written, kill and resume works, export loads, and a 10-structure eval through `generate_conditional.py` with the exported checkpoint.
- [ ] Final whole-branch review (fresh reviewer, most capable model). Fix pass. Full predeploy green on a quiet login node. Then ask the user to approve the overrun sbatch for the 11 h run and the follow-up eval.
