# GRPO reward fine-tuning for stability (multi-property Zatom) — design

Status: draft for approval, 2026-12-22 (revised after builder check). Branch `rl-grpo` (worktree `/global/u1/g/gautama/projects/zatom-rl`,
branched from `multiprop-cfg` at 3171507).

## Intent

The multi-property model (`multiprop-epoch@13-step@2827.ckpt`, run g0q5jkq3) follows its conditions
well when used one property at a time, but its structures are not stable enough. With band gap
guidance 5, 33% of novel structures are metastable (e_above_hull < 0.1 eV/atom) against 72% for
MatterGen, which finds about 2.5x more metastable novel structures and band gap hits. Combined
conditions dilute each other, and raising guidance does not fix that.

The user wants reinforcement learning whose **main job is to drive physical stability**, while still
honouring whatever conditions were requested. Success, in the user's words: **a clear improvement
(in stability) without losing condition accuracy.**

## Goals

1. Raise the metastable-novel rate of generated structures, and with it the stable rate.
2. Keep (or improve) condition accuracy for every property: band gap hits, exact chemical system,
   required elements, formation energy, e_above_hull targets.
3. Keep classifier-free guidance and unconditional generation working (any subset of conditions,
   including none).
4. One run of about 11 hours on overrun, resumable across preemption, producing a checkpoint the
   existing eval (`eval_multiprop.sh` / `multiprop_eval_sets.sh`) can evaluate unchanged.

## Non-goals

- Closing the full gap to MatterGen in this run. One run of ~80 iterations is a first pass. If it
  works, a later run continues from it.
- Training on Alex-MP-20 (separate, stage 2 of the multi-property design).
- New properties or new predictors.

## Anti-goals (failure even if the reward goes up)

- **Reward hacking:** collapse onto a few structures, onto known MP20 materials, or onto structures
  that exploit CHGNet errors. Example: below-hull energies that are predictor artefacts.
- Losing condition accuracy, or breaking CFG / unconditional sampling.
- A checkpoint the existing eval cannot load or evaluate.

## Decided with the user

### Algorithm: GRPO

The user asked for GRPO. For each condition set, G structures are sampled. Each structure's
advantage is its reward normalised within its group: (R − group mean) / (group std + 1e-4). The
policy update uses the clipped ratio objective plus a KL penalty toward the starting model (a frozen
copy of epoch 13).

### Reward

```
R = valid · S(e_above_hull) · (floor + (1 − floor) · C) · N
```

- **valid**: 0 for structures that fail decoding or validity checks, or whose CHGNet relaxation
  fails. Nothing else is computed for them.
- **S — stability, the dominant term.**
  - S = sigmoid((0.1 − max(e,0)) / 0.03) / sigmoid(0.1 / 0.03), clamped to [0.02, 1].
  - That gives ≈1 at or below the hull, 0.87 at 0.05, 0.52 at 0.1, 0.17 at 0.15, and the 0.02
    floor beyond about 0.25 eV/atom. Low but never zero for unstable structures (user: "not 0,
    but closer").
  - It is **capped at e ≤ 0**: no extra reward for below-hull energies, which are often CHGNet
    errors.
  - The steepest part is at the metastable line, so metastability is the main target, with a
    continued gentle push toward the hull (user: metastable is the target and should also raise
    stability).
  - Plus a small penalty when relaxation moved the structure a lot, so generated structures start
    near a minimum. Builder sets the size. Suggest a factor exp(−rms_dist/0.5), floored at 0.5.
- **C — conditions**: the product of scores in [0, 1] over **requested** conditions only (empty set
  gives C = 1, so R = S·N).

  | Condition | Score |
  |---|---|
  | band gap | min over ALIGNN and MEGNet of exp(−½((pred − target)/0.5)²) |
  | formation energy | ALIGNN, exp(−½((pred − target)/0.2)²) |
  | chemical system | 1 if exact; otherwise 0.5 · Jaccard(element sets) |
  | required elements | fraction of required elements present |
  | e_above_hull target | target 0: carried by S. Above 0 (about 38% of MP20 labels): exp(−½((e − target)/0.05)²) in C |

- **floor = 0.25.** A stable structure that misses its conditions still earns about 0.25. An on-target
  structure that is unstable earns little, because S multiplies everything.
- **N — novelty / uniqueness = 0.65** if the structure matches MP20 (the eval's StructureMatcher
  novelty check) or duplicates an earlier structure in the same iteration, else 1. A mild but real
  penalty: reproducing known materials shows the model is learning real physics, but novel
  structures of equal quality always score higher (user: "mild but extant, maybe 0.6/0.7").

### Budget

About one 11-hour training run on overrun, with the existing pattern: `--time-min=01:00:00`,
requeue on preemption or time limit, the pre-deploy gate, checkpoints copied to CFS at the end.

## Facts the design relies on (from the code)

- **Atom types:** `DiscreteInterpolant.step` makes a continuous-time jump with explicit per-step
  transition probabilities (`step_probs`). The exact log-probability of the drawn transition is
  available at every step, in the eval sampler as it is.
- **Continuous modalities are *not* Gaussian in the eval sampler** (found by the builder check).
  `SDEMetricInterpolant.step` multiplies two independent N(0,1) draws (`sample_noise(...)` times
  `sqrt(2·g·w)·randn_like(...)`) and scales the noise by `dt`, not `sqrt(dt)`. With w = 0.01 the
  noise is tiny (about 0.06 at the first step, about 5e-3 by t = 0.5). There is no clean
  log-probability, and importance ratios would be unstable. In practice the eval sampler is close to
  the deterministic ODE.
- The model predicts the endpoint x̂₁; velocity v = (x̂₁ − x_t)/(1 − t); score =
  (t·v − x_t)/(1 − t) (`SDEMetricInterpolant.calculate_score`).
- `TFT._step` runs the model under `torch.no_grad()`.
- Guidance combines K batch copies (`make_plan`, `forward_with_cfg`); per-property guidance needs
  1 + |S| copies (up to 6).
- Sampling uses 100 steps (log schedule). Generating 200 structures with 2 guidance copies took
  about 7 min on one A100 in the eval.
- `pos` (Cartesian) is also stepped, but crystals train with pos_loss = 0. Builder: confirm it is
  inert for crystals, and leave it out of the policy log-probability if so.
- Reward predictors live in different environments:
  - CHGNet relaxation and the hull use the zatom image (`mlff_relax.py`, ehull stage);
  - ALIGNN is in `/pscratch/sd/g/gautama/envs/alignn1`;
  - MEGNet is used by the eval's megnet stage.
- The worktree has no `data/` or `checkpoints/` (untracked in the main checkout). Link or point to
  the main checkout's copies.

## Rollout sampler: Gaussian SDE for training, unchanged sampler for eval (my call)

Following Flow-GRPO (train with a stochastic sampler, evaluate with the deterministic one), RL
rollouts use a **separate, marginal-preserving Gaussian SDE** for the continuous modalities:

```
x_{t+Δt} = x_t + [v + ½σ_t²·score]·Δt + σ_t·√Δt·ε,     ε ~ N(0, I)
σ_t = a·sqrt((1 − t)/t)      (a ≈ 0.7, tuned so samples stay valid; zero noise on the final steps)
```

- Each step is an exact Gaussian with log-probability and closed-form KL (same σ for policy and
  reference).
- Fractional coordinates use the minimum-image difference.
- Atom types keep the existing discrete jump, with its exact log-probability.
- **The eval sampler is not changed**, so the epoch-13 baseline numbers stand and the final
  checkpoint is evaluated exactly like every earlier model.
- Risk, stated: RL improves the SDE-sampled distribution, and the gain must transfer to the
  near-ODE eval sampler. Flow-GRPO reports that it does. The per-iteration probe (below) samples
  with the eval sampler to watch transfer directly.
- Before training: check that the SDE sampler at the chosen a gives roughly the same validity and
  metastability as the eval sampler on epoch 13 (a few hundred structures, login GPU or the first
  iteration).

## Training loop (per iteration)

1. **Conditions.** Draw P condition sets. Each comes from a random MP20 training structure, keeping
   a random subset of its five properties so combinations are physically consistent. About 20% of
   sets are empty (unconditional).
2. **Rollouts.** Sample G structures per set with the rollout SDE. Guidance (my call): for each
   group, draw a shared scale from {1, 2, 3, 5}; for about 25% of multi-property groups, use
   per-property guidance instead (scales drawn from the same set). Covering the eval's scales keeps
   CFG working across strengths rather than at one trained scale. Store each trajectory's states,
   transitions and old log-probabilities per step.
3. **Rewards.**
   - Decode; run validity, novelty against MP20 and within-iteration duplicate checks.
   - CHGNet relaxation, **capped** (about 100–200 FIRE steps) for speed; full relaxation is used
     only in the final eval.
   - e_above_hull against the MP2020-corrected hull used by the eval.
   - ALIGNN/MEGNet band gap and ALIGNN formation energy only where those conditions were requested.
4. **Update.** A few epochs over the stored rollouts. Each epoch scores a random subset of the
   stochastic steps (about 10 per trajectory) under the current weights. Loss = clipped GRPO
   objective + β·KL to the frozen reference. The KL uses the closed form for the Gaussian steps
   and the categorical KL for atom-type steps.
5. **Log and checkpoint** every iteration:
   - model, optimizer, RNG, iteration counter, reward statistics;
   - per-iteration metrics: mean R, mean S, metastable rate, stable rate, per-condition ok rates,
     novelty and uniqueness rates, KL, clip fraction.

Starting values (builder may tune within reason): P = 32, G = 8 (256 structures per iteration),
Adam lr 1e-6 to 1e-5, clip 0.2, β = 0.04, 1–2 update epochs, about 80 iterations in 11 h.

## Evaluation and success

- Run the existing eval sets on the final RL checkpoint (best by a held-out reward probe, or the
  last one): mp_bg_cfg5, mp_ehull_cfg2, mp_chemsys_cfg2, mp_eform_cfg2, mp_combo_pp,
  mp_combo_shared. Compare with epoch 13 (already evaluated) and MatterGen.
- **Win** = metastable-novel and metastable rates clearly up **and** per-condition accuracy not
  worse than epoch 13 on every set. My call on reading this with finite samples (250–1000 per set):
  - "clearly up" = statistically significant (two-proportion test, p < 0.05) on the metastable rate
    of the combined eval sets;
  - "not worse" = no condition metric drops significantly (p < 0.05) on any set;
  - for mp_ehull_cfg2, whose condition is the stability target itself, only the stability metrics
    apply.
- Goal 3 check: also evaluate the final checkpoint unconditionally (guidance 0) and on one
  single-property set at a scale not in the original eval, so broken CFG would show.
- Guarding against evaluator overfitting: the eval uses full (uncapped) CHGNet relaxation. Where a
  second MLFF (for example MACE) is available, re-check e_above_hull of the final sets with it.
  Report uniqueness and novelty next to the metastable numbers so collapse is visible.

## Left to the builder

- Reward-scoring architecture across environments: persistent worker processes, or calls to the
  existing eval scripts on a directory of CIFs. Constraint: per-iteration reward overhead, beyond
  the relaxations themselves, under about a minute.
- How the gradient-carrying step and the log-probability re-scoring hook into `TFT`, without
  changing the eval sampling path.
- How the 4 GPUs split rollouts, rewards and updates (DDP or a single learner with reward workers).
- Exact relaxation cap, logging format, held-out probe design.
- Tests: reward function values (the tables above), log-probability correctness (re-scoring a stored
  transition under unchanged weights gives the stored log-prob; the clipped ratio is 1), a resume
  test, and a tiny end-to-end iteration on the login GPU before any sbatch.
