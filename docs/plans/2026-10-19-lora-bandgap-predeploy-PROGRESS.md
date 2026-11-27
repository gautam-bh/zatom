# LoRA band gap — pre-deploy test plan: WORKING NOTES (resume point)

Task (user, 2026-10-19): read all Perlmutter traces/logs for the conditional (band gap LoRA)
training pipeline, list every issue found (from logs and in general), and build a plan for
local tests to run before deploying to Perlmutter GPU nodes. Deliverable = plan doc
(`2026-10-19-lora-bandgap-predeploy-tests.md`, same dir). No code changes requested yet.

## Status
- [x] Read all 7 SLURM .err logs in scripts/perlmutter/regular/logs/
- [x] Read launcher/smoke/diag scripts, experiment + callback configs, LoRA/embedder/callback code
- [x] I-1 ROOT CAUSE CONFIRMED: zatom.py:571-573 finetune_fm -> loss = aux only; decoder-block LoRA disconnected. Reproduced on CPU (docs/plans/diag/grad_flow.log).

- [x] Review zatom.py training_step/band_gap path, datamodule, val loop for further issues
- [x] Write the plan doc (issues §2 + test suite §3 drafted; only I-1 mechanism pending)
- grad_flow.py needed: trainer stub w/ datamodule, overfit_batches=0, global_step=0; and set
  batch.sample_is_periodic / node_is_periodic before model.forward (training_step normally does it).
  Fresh output -> scratchpad/grad_flow.run2.log
- 2026-10-19 (session 2, login03): scratchpad /tmp was node-local and lost. Diagnostic moved to
  docs/plans/diag/grad_flow.py, output docs/plans/diag/grad_flow.log.
- USER SCOPE (session 2): "just build the plan" — NO code/config changes; user reads everything before
  confirming any implementation.

## Run history (chronological)
| Job | Date | Failure | Root cause | Status |
|---|---|---|---|---|
| 55419435 | 07-05 | `SyntaxError` in scripts/generate_id.py (py2-style interpreter?) -> empty WANDB run_id -> `SettingsValidationError: Invalid value for property run_id: .` | launcher called `python scripts/generate_id.py` outside container (host python lacks type hints support / not py3) | fixed: launcher now uses `tr -dc ... /dev/urandom` |
| 55777952 | 07-12 | `wandb UsageError: api_key not configured (no-tty)` | no W&B creds in batch env | fixed: preflight cred check |
| 56395971 | 08-07 | W&B 401 on rank0 (offline mode still hits graphql via wandb.Table) -> other ranks hang in ALLREDUCE 30 min NCCL timeout -> abort | invalid key; rank0 death not propagated -> 30-min hang | preflight auth added; NCCL timeout hang remains a general risk |
| 56547853 | 08-09 | CUDA OOM in training_step attention (bs=128 default from joint) | B_eff = batch x multiplicity(8); dense fp32 attn w/ explicit mask (no flash) | bs reduced |
| 56548543 | 08-09 | OOM, bs=32 accum=4 | same; L=446 | |
| 56750303 | 08-12 | OOM, bs=32 | same | -> bs=8 accum=16 |
| 56923536 | 08-13 | DDP `Expected to have finished reduction in the prior iteration` — 80 trainable params (indices 132–211 of 212) got no grad; peak mem ~47.8 GiB/GPU at bs=8 | TBD (being diagnosed) | OPEN — latest blocker |

## Observations so far (feed into issues list)
- `configs/strategy/optimized_ddp.yaml`: find_unused_parameters=false, static_graph=false.
- `num_aux_layers: 0` but auxiliary_tasks exist; `separate_energy_force_transformers: true`.
- LoRA wraps every Linear named q/k/v/o_proj anywhere in model (inject_lora walks whole tree),
  so modules unused in the matbench forward path get trainable LoRA params -> DDP unused.
- `model.strict_loading = False` in train_fm.py -> a LoRA key remap bug would silently leave
  base weights random. Need a test asserting no missing base keys after load.
- `on_load_checkpoint` aux-head reinit only checks qm9/omol25/mptrj, not matbench global_property.
- Smoke script `/tmp` MEMLOG copied after run; PASS message hardcodes "16 batches" (stale).
- diag script header still references bs=32 analysis; MEMLOG not trap-killed.
- Smoke OOM jobs: smoke script referenced "multiplicity cut 8 -> 2" in comment but config keeps 8 (stale comment).
- CPU smoke run 07-19: trainer.test() FileNotFoundError on pretraining author's best_model_path
  (fixed in f7d388d by popping callbacks state).
- No python on login host; container image registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1 works via
  `shifter --image=... python` on login node (torch 2.8.0+cu128, lightning 2.6.0) -> local CPU tests feasible.
- Existing tests: tests/test_cfg_band_gap.py (embedder + LoRA unit tests only).
- Model summary (job 56923536): trainable 1.9M / 164M total. 212 trainable tensors = 4 (embedder) +
  16 trunk layers x 4 proj x 2 (=128) + 5 cross-attn decoder blocks x 2 attn x 4 proj x 2 (=80).
  Unused indices 132..211 = exactly 80 -> strongly suggests the 5 cross-attention decoder blocks'
  LoRA params (registered after trunk). Code path looks like they ARE called in forward
  (transformer_module.py:514-548), so verifying with a real CPU fwd/bwd:
  scratchpad grad_flow.py (instantiates datamodule+model in container, one batch, lists grad=None).
  Container needs `--env=PROJECT_ROOT=$PWD`; model must be built like train_fm.py (pop datasets._target_).
- Checkpoint-selection metric `val_matbench/aux_global_property_loss` = aux band-gap PREDICTION loss,
  while band gap is also fed in as CONDITIONING -> label leak; metric says nothing about conditional
  generation quality. Flag as design issue.
- Val loop: per-rank `gen_metrics_dict` keys logged with sync_dist -> if key sets differ across ranks
  (e.g. 0 valid samples on one rank) => NCCL deadlock (cf. 30-min ALLREDUCE hang in 56395971).
- band gap de-normalization reads `self.trainer.datamodule.matbench_train_dataset` inside forward ->
  forward can't run without a trainer+datamodule (affects tests and inference).
- [x] PLAN COMPLETE (session 2). Awaiting user review; do not implement until confirmed.

## Decisions (user, 2026-10-20)
- **Band gap roles.** The generator *conditions* on band gap (`BandGapEmbedder`, raw eV) and must be
  trained on the generative flow-matching loss. *Predicting* band gap is the evaluator's job only
  (`scripts/eval_bandgap/predict_bandgap.py`: external MEGNet via matgl, ALIGNN optional). Zatom's
  in-model aux `global_property` head isn't the training objective. At most it's an optional
  small-weight side loss. So the I-1 fix must put the generative loss back into the objective; don't
  use `find_unused_parameters=true`. I-6 follows from this: select checkpoints on a generation
  metric, not `val_matbench/aux_global_property_loss`.
- **Workflow.** Develop on the local machine, push to `origin/bandgap-conditioning`, and pull on Perlmutter
  only to submit jobs. Keep shared context in this repo (`docs/plans/`), because Claude memory on
  Perlmutter doesn't sync to the local machine. T0/T1 tests should run in a plain local env
  (no Shifter); T2 stays on Perlmutter GPU.
- Implementation is still not approved: the user reviews the plan locally first.

## Implementation ledger (session 3, 2026-10-20, local Mac)
User approved implementing the whole plan (§4 order), running what can run locally, and building
(not running) the GPU / heavy tests for Perlmutter. Branch: `bandgap-conditioning`.
- Local env: conda env `zatom` (py3.10, `pip install -e .`), CPU only. Run tests with
  `~/miniconda3/envs/zatom/bin/python -m pytest tests/predeploy`.
- Ruling: worked directly on `bandgap-conditioning` (no worktree) — it is already a feature
  branch and the user develops here — cost if wrong: none (nothing touches `main`).
- Ruling: the plan has no per-task briefs, so §4's numbered order is the task list and this
  section is the ledger — cost if wrong: none.
- New finding I-13: matbench "val" set = the full train split. `joint_datamodule.py` builds
  val from `split="train"` and keeps `max(train_subset_size, 0.1*N)` = all 106k rows at
  proportion 1.0. Val loss is training loss; best-ckpt selection can't detect overfitting.
- New finding (refines I-3): `forward` pads every batch to the dataset max
  (`max_num_nodes = len(num_nodes_bincount)-1`, 444 for matbench) via `to_dense_batch`, so in the
  current code attention memory per step depends on B_eff only. Caveat: job 56547853's OOM asked
  for 1.30 GiB, which fits L=206 at bs=128, not L=444 -- that run may have had a different
  `num_nodes.pt`. T1-6 checks the padding; T2-1 measures the real peak.
- Ruling (I-1): new hparam `model.finetune_loss` = `aux_only` (default, unchanged upstream
  behavior) | `generative` | `generative+aux` (+ `finetune_aux_loss_weight`, default 0.1);
  `lora_bandgap.yaml` sets `generative`. `task_name` stays `finetune_fm` (on_load_checkpoint
  needs it) and `find_unused_parameters` stays false — cost if wrong: none for other finetunes.
- Ruling (I-6): `model_checkpoint.monitor = val_matbench/loss` (conditional flow-matching loss
  on val batches, mode min). The eval-pipeline gap MAE can't run inside the val loop (external
  MEGNet). Caveat I-13: val batches are training data — cost if wrong: best ckpt ≈ latest ckpt.
- Ruling (I-2): `save_on_exception: False` for `last_model_checkpoint` in lora_bandgap. Verified in
  Lightning 2.6 source that `on_exception` uses `format_checkpoint_name`, i.e. the crash ckpt is
  indistinguishable from a periodic `{epoch}-{step}.ckpt`. SLURM requeue covers preemption.
- Ruling (I-4): `strategy.timeout = 10 min` (timedelta) in lora_bandgap. Risk: any collective that
  legitimately waits >10 min (e.g. rank 0 processing matbench from scratch while others wait)
  would now abort; matbench is already processed on Perlmutter — cost if wrong: one failed job.
- Ruling (I-5): `on_load_checkpoint` raises if an init run's checkpoint lacks any non-LoRA,
  non-embedder weight of the LoRA model (only when lora_rank > 0). Unexpected keys aren't
  checked there (a remap miss already shows up as missing) — T1-1 checks both on the real ckpt.
- Ruling (I-8): `Zatom.setup()` caches the band gap (shift, scale) from the datamodule;
  `forward` uses it (falls back to `trainer.datamodule`) and no longer touches `self.trainer`
  when none is attached. Other datasets' aux paths still read the datamodule (untouched).
- Ruling (I-9): not changed. Re-initializing the matbench `global_property` head would hand the
  LoRA run a random frozen head, and could change upstream matbench property finetunes that use
  the pretrained head — cost if wrong: none for the LoRA run (`generative` ignores the aux head).
- Ruling (I-10/11/12): stale smoke/diag text fixed; prod launcher now copies top-k + last.ckpt
  to `${CFS_CKPT_DIR:-/global/cfs/cdirs/m5008/$USER/zatom_checkpoints/...}` (non-fatal; path is a
  guess — override if m5008 CFS isn't writable), logs code commit + image, and exits with the
  training status (it used to always exit 0).
- Ruling (gate): `scripts/perlmutter/predeploy.sh` (not a Makefile; the repo has none) runs
  tests/predeploy and writes `.predeploy_ok` = HEAD on a clean tree; both launchers refuse to start
  unless it matches HEAD (`SKIP_PREDEPLOY=1` overrides). The stamp is gitignored, so it must be
  produced on Perlmutter (login node, via shifter) after `git pull`.
- Ruling (tests): conftest stubs `fairchem` and `jvp_flash_attention` when absent (macOS: no
  GitHub access for fairchem here; no triton). Neither is used by the LoRA matbench path.
- Env note: `mendeleev` is imported by `zatom/utils/data_utils.py` but missing from
  pyproject.toml; installed by hand locally. Not changed in pyproject (container already has it).
- New finding I-14 (fixed): `train_fm.py` tested `trainer.checkpoint_callback.best_model_path`,
  but `checkpoint_callback` is the *first* ModelCheckpoint = `last_model_checkpoint` (monitors
  `global_step`) in every callbacks config in the repo, so `trainer.test()` loaded the latest
  periodic ckpt, not the monitored best. Found by T1-10. Fix: `best_checkpoint_path()` picks the
  callback whose monitor == `callbacks.model_checkpoint.monitor`, else the old behavior.
  Ruling: applies to all runs, not just LoRA (it is what the `train` docstring promises) —
  cost if wrong: other experiments' test metrics now come from their best ckpt, not their latest.
- Evidence I-1 (local, tiny model, real matbench batch): with `finetune_loss=aux_only` (= old
  code) loss == aux loss (0.9614) and 80/100 trainable tensors get no grad, all in the 5
  `*_cross_attention` decoder blocks — same pattern as job 56923536. With `generative`: T1-2 green.
- Local data note: `JointDataModule.setup` downloads/processes MP20, QM9, QMOF even at
  proportion 0.0 (only OMol25/GEOM/MPtrj are skipped). First local run: ~18 min, 2.5 GB in data/.
  Not changed (out of plan scope).

### Status / handoff (end of session 3)
- Local (macOS, CPU): `pytest tests/predeploy tests/test_cfg_band_gap.py` -> 43 passed, 3 skipped
  (T0-4 no W&B creds; T0-7 and T1-1-real need PRETRAINED_CKPT_PATH), 3m46s. T1-6: matbench
  num_atoms p99=144, pad=444, B_eff=64 -> attention lower bound 19.6 GiB. T1-8 DDP (gloo, 2 ranks)
  trains clean; with rank 0 killed and a 30 s timeout the job exits in ~100 s.
- Final review: self-review only (no reviewer subagent was spawned; user didn't ask for one).
- To do on Perlmutter (needs GPU or the real checkpoint), in order:
  1. `git pull`; `PRETRAINED_CKPT_PATH=<base.ckpt> bash scripts/perlmutter/predeploy.sh`
     (runs T0-4 W&B, T0-7 and T1-1 on the real ckpt in the job image; writes `.predeploy_ok`).
  2. T2-1: `salloc -q interactive -C "gpu&hbm80g" -N 1 -G 1 -t 30 -A m5008`, then
     `shifter --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1 --env=PROJECT_ROOT=$PWD python tests/predeploy/gpu/t2_1_peak_memory.py`
     (peak must be <= 70 GiB; generative loss now backprops through the decoder blocks).
  3. T2-2: `sbatch scripts/perlmutter/regular/smoke_lora_bandgap.sh <base.ckpt>`.
  4. T2-3: `bash tests/predeploy/gpu/t2_3_resume_smoke.sh <base.ckpt> <smoke job id>`.
  5. Only then the 18 h job. Decide I-13 (val = train split) before relying on best-ckpt selection.

## Perlmutter results (session 4, 2026-11-08, login34/login12)
- `m5008_g` GPU allocation exhausted (40000/40000 node-h), so sbatch is refused. With supervisor
  approval, T2 ran on login12's single shared A100-PCIE-40GB (~29 GiB free; another user's process held 11 GiB).
- Predeploy (`PRETRAINED_CKPT_PATH=checkpoints/zatom_1_l_joint_pretraining_paper_weights.ckpt`):
  36 passed, 0 skipped, 7m13s; `.predeploy_ok` = 54598ec.
- T2-1: bs=8 OOMs on 29 GiB, as expected. Measured with a `--batch-size` copy of the script
  (multiplicity 8, pad 444, generative loss): bs1 6.1, bs2 11.5, bs4 22.3 GiB peak, linear at
  0.7 + 5.4*bs. Extrapolated bs=8 is ~44 GiB, under the 70 GiB budget (80 GB A100). Not measured directly.
  Logs: scripts/perlmutter/regular/logs/login12_t2_1_bs{1,2,4,8}.log.
- T2-2 (1-GPU variant: no srun/DDP, bs=4, accum=4, 16 batches = 4 optimizer steps, same
  overrides otherwise): PASS. W&B online run smokeyp9m83; `val_matbench/loss` logged; wrote 0-2, 0-4,
  last and lora-bandgap-epoch@0-step@4.ckpt; trainer.test() loaded the lora-bandgap best ckpt. 393 s.
- T2-3 (same run id/date): PASS. Restored all states from `0-4.ckpt`. Caveat: run 1 had finished its
  only epoch, so the resumed run restored and ran val/test but trained no new steps.
- NOT covered: 4-rank DDP/NCCL on GPU (T1-8 covers gloo on CPU), and direct peak memory at bs=8.
- Observation: train/lengths_scaled_loss = 263 at step 4 (val 1.09), and T2-1 single-batch losses
  ranged 85-1816. Large spikes in the lengths term; worth checking before the 18 h run.
- T2-2 on GPU nodes (job 61064951, overrun QOS on m5008_g, 4x A100-80GB, bs=8, accum=16): PASS.
  Waited 1.5 h in the queue, ran 4m49s. 4-rank DDP/NCCL trained 64 batches (4 optimizer steps) with no
  unused-param error. Peak 47853 MiB/GPU (nvidia-smi, includes the CUDA context), matching the ~44 GiB
  extrapolated allocation. trainer.test() used lora-bandgap-epoch@0-step@4.ckpt. W&B run smokekgxh8v.
  4-GPU T2-3 not yet run; t2_3_resume_smoke.sh needs `-q overrun -A m5008_g --time-min` while m5008_g is empty.

## Session 5 (2026-11-10, login10): lengths loss spikes and I-13
- **Lengths loss spikes: investigated, not a bug, no code change.** Diagnostics are in docs/plans/diag/lengths_loss*.
  - Data: matbench's scaled lengths have a heavier tail than MP20 (max per cell p99 14.6 vs 10.3,
    max 47.7 vs 22.2; matbench up to 444 atoms vs MP20's 20).
  - Pretrained model, before any LoRA update, 40 batches at bs=4: total loss 2.8-38.5. The x_1 length
    error falls with t but stays heavy-tailed (median err2 0.014 at t>0.95, mean 0.12), and predictions
    are less anisotropic than the true cells. Cells with max scaled length >10 have 9x the mean err2.
    InverseTimeFactor (1/(1-t)^2, clamped to 100) multiplies these errors near t=1, so the top 1% of
    samples carry ~33% of the weighted lengths loss.
  - Ruled out: the randomly initialized BandGapEmbedder (it adds into the time conditioning). Zeroing
    its output layer barely changes the error (mean err2 0.266 -> 0.261; t>0.86: 0.155 -> 0.139).
  - Training, 40 optimizer steps (bs=2, accum=8): median loss flat (5.3/6.7/6.1/5.1 by quarter), spikes
    up to 42 that come and go. No drift or instability. Gradient clipping (norm 0.5) bounds each spike.
  - The smoke runs' 263 / 14.1 values are single micro-batches (train metrics log on_step only, and
    log_every_n_steps=100 kept only the last). Consistent with one large cell drawn at high t.
  - Ruling: leave the objective alone (it matches pretraining). Expect noisy per-step train/loss in W&B
    and judge progress on val_matbench/loss.
- **I-13 fixed:** `datasets.matbench.val_holdout_fraction` (default 0.0 = old behavior). lora_bandgap sets 0.05:
  train 80646 / val 4244, zero overlap; previously 84890 / 84890 identical. Seeded with `holdout_split(seed=0)`,
  so every rank and every resume sees the same split. Test: tests/predeploy/test_t1_splits.py.

## Session 5b (2026-11-10): ROOT CAUSE of the lengths loss blowup, plus preemption safety
- **Supersedes the "not a bug, no code change" ruling above.** Root cause: MP20 (the pretraining data)
  is Niggli-reduced (`build_crystal(niggli=True)`), but matbench structures went in raw. Cells with
  a <= b <= c: MP20 99.9%, matbench 74.6%. The model learned the convention: on unsorted cells it predicts
  sorted, near-isotropic lengths even at t~0.95. Diagnostic (pretrained model, same seed/batches):
  unsorted cells are ~27% of samples but ~74% of the weighted lengths loss (7.5x per sample, and 11.5x
  err2 at t>0.9).
- Fix: `canonicalize_crystal` (factored out of MP20's `build_crystal`) plus `Matbench(niggli=...)`,
  `datasets.matbench.niggli` (default false; processed file `*_niggli.pt`); lora_bandgap sets true.
  Same-seed forward diag: mean batch loss 11.5 -> 6.7, max 61 -> 19; lengths err2 at t>0.9 0.134 -> 0.029.
  40-step training (bs2, accum8): max train loss 58.8 -> 13.3, lengths max 50.8 -> 3.8, held-out val loss
  10.8 -> 3.4 (lengths 6.8 -> 1.0, angles 1.12 -> 0.30). Tests: tests/predeploy/test_t1_niggli.py.
- Ruled out (diag): random BandGapEmbedder init (zeroing it barely changes the error); the dummy
  matbench spacegroup=1 (`conditioning.spacegroup: false` in the checkpoint and here, so the label is
  zeroed before the embedder; null and spglib labels gave identical losses). The dataset embedder is
  keyed by periodic/non-periodic, same row as MP20.
- Residual: cells with max scaled length >10 (~1% of samples) still have high err2 (4.6). This is the
  heavy tail matbench has and MP20 lacks; left alone.
- **Preemption safety for overrun** (tests/predeploy/test_t0_preempt.py, gpu/t2_4_preempt_resume.py):
  - last_model_checkpoint is now time-based (20 min, keep 2 newest). The old every_n_train_steps=5000
    never fired: an epoch is ~157 optimizer steps (~37 min), so the whole run is ~2700 steps.
  - Launcher: overrun on m5008_g, --time-min=02:00:00, --requeue, --signal=B:USR1@180 (self-requeue
    before the time limit, which SLURM never requeues), --open-mode=append. The run id and date persist
    in /pscratch/.../zatom_run_state/lora_bandgap_<jobid>.env, so a requeued job resumes the same run.
    Helpers live in scripts/perlmutter/regular/lora_bandgap_requeue.sh.
  - T2-4 (login GPU, emulated SIGTERM preemption): PASS. Resumed 0-48.ckpt and trained to step 300.
    The Timer is cumulative (Lightning restores `_offset`; 777 s vs 635 s for run 2 alone), so max_time
    bounds total training across requeues. Known, harmless: each preemption leaves one extra step ckpt
    (the restored file isn't in its own top-k list); resume still picks the newest.
  - The smoke script nulls train_time_interval, since its every_n_train_steps=2 override can't coexist
    with it. t2_3 takes T2_SBATCH_ARGS.
- Niggli equivalence, exhaustive (docs/plans/diag/niggli_match.py): every matbench structure, rebuilt
  from the `*_niggli.pt` processed data, matches its raw original under a strict StructureMatcher
  (primitive_cell=False, attempt_supercell=False, scale=False). Atom count, composition and volume
  (to within 0.1%) agree for all 106113 (train 84890, test 21223): 0 mismatches.
- T2-4 rerun on f924c51 (login13): PASS. Preempted at step 23, resumed 0-23.ckpt, finished at step 300,
  timer 1741 s (cumulative).
- T2-2 on GPU nodes, final code (job 61123395, 7a3801a, overrun on m5008_g, 4x A100-80GB, bs=8, accum=16,
  Niggli data + held-out val + timed ckpts): PASS. Waited 43 min, ran 4m52s; peak 47853 MiB/GPU (unchanged).
  Compared with job 61064951 (raw cells, val = train): val_matbench/loss 7.95 -> 4.99, val lengths
  4.22 -> 1.38, test lengths 14.10 -> 1.90. W&B run smoke6orxh9.

## Full run (job 61141896, f8b08bd, overrun on m5008_g): COMPLETED 2026-11-21

- Submitted 2026-11-11 02:21; pending ~6 days (maintenance, then priority). Overrun GPU jobs asking for
  >2 h almost never started (9 of ~1400 in Nov 12-15), so TimeMin was lowered 2 h -> 1 h on the queued
  job (`scontrol update`); it started 2026-11-17 01:08 PST. Backfill then shrank its TimeLimit to 1:19,
  which persisted across requeues. The launcher's `--time-min` is now 01:00:00.
- Ran as 15 pieces (14 self-requeues via USR1), Nov 17 01:08 -> Nov 21 01:03 PST. Every piece resumed
  the newest timed step ckpt (up to 20 min lost per piece), same run identity and W&B run (pqxywuca).
  Full 11 h max_time used: 2978 steps, epochs 0-18; exit status 0. Best/last copied to
  /global/cfs/cdirs/m5008/gautama/zatom_checkpoints/finetune_fm/lora_bandgap_arch-tft_160M_2026-11-17_01-08-33/.
- val_matbench/loss 2.10 (epoch 0) -> best 1.40 (epoch 16, `lora-bandgap-epoch@16-step@2686.ckpt`).
  atom types 0.51 -> 0.29, frac coords 0.45 -> 0.39, angles 0.24 -> 0.18, all steady. lengths flipped
  between ~0.6 and ~1.3, including on reruns of the same step after a requeue.
- Test (best ckpt, 21223 structures): loss 2.69, lengths 1.81 (val 0.52); other terms match val.
  In-loop sampling (40 samples): comp valid 0.725, struct valid 0.60, valid 0.525.

### Lengths loss: large cells, not the model (docs/plans/diag/rescore_ckpt.py, rescore_ckpt.log)

Fixed-seed replay of `evaluation_step` (eval-mode forward, mean of per-batch means), 3 seeds, full val
(4244) and test (21223), best (step 2686) and last (step 2978):

| ckpt | split | lengths, seeds 0/1/2 | lengths without max-scaled-length >10 cells |
|---|---|---|---|
| best | val | 0.56 / 0.99 / 1.23 | 0.50 / 0.49 / 0.53 |
| best | test | 2.58 / 1.41 / 1.63 | 0.50 / 0.51 / 0.51 |
| last | val | 0.56 / 1.00 / 1.24 | 0.50 / 0.50 / 0.54 |
| last | test | 2.59 / 1.42 / 1.64 | 0.51 / 0.52 / 0.52 |

- Same weights and structures, different t draws: lengths moves 2x on val and ~1.8x on test. Without the
  ~1.3% of cells with max scaled length >10 (49 in val, 276 in test; same share in train) it is ~0.50-0.54
  everywhere, val and test alike.
- A large cell that draws t >= 0.9 (time weight capped at 100) dominates: one structure contributed a
  weighted loss of 1858-2992 on val (+0.4-0.7 to the mean) and up to 18329 on test (err2 ~183, i.e. a
  scaled length off by ~13). The top 5 structures carry 47-64% of the loss on most passes.
- So the val/test gap and the epoch-to-epoch flips are evaluation variance from a few giant cells. The
  model generalizes (other terms identical on val and test) but is genuinely poor on very large cells.
- Best vs last are indistinguishable (all terms within ~0.01-0.02); "best" was a lucky val draw. Use
  either; last is the natural choice. Checkpoint selection on val_matbench/loss is unreliable as is:
  for future runs, monitor a fixed-seed or trimmed metric, or exclude/clip giant cells from the monitor.

### Eval pipeline (scripts/eval_bandgap), tested on the smoke ckpt and the best ckpt

- Fixed: generate_conditional.py called `configure_model()` (needs a Trainer) and never set
  `max_num_nodes` (set only in `forward`); sun_filter.py lacked the alloy and >1e7 oxidation-state guards
  of zatom.eval.crystal.smact_validity (hung >10 min on a 10-element composition) and assumed the old
  2-tuple PyG file layout; compute_ehull.py's figshare link pointed at MPtrj (hull: article 22715158,
  file 48241624; the download contains the 2024-08-07 hull).
- Stages 1-3 and 6 (prepare/collect) run. Best ckpt, 40 structures at 0.5/3.0 eV: comp valid 0.675,
  struct valid 0.50, valid 0.35, 10 survivors. Stage 4 (unpickling the downloaded hull) and stage 5
  (`matgl` not installed anywhere) still need the user's go-ahead.

## Evaluation of the fine-tuned model (2026-11-26/27)

Full results, methods and caveats: docs/plans/2026-11-26-lora-bandgap-eval-RESULTS.md (tables
regenerated by docs/plans/diag/eval_summary.py). In short:
- band gap conditioning works weakly (relaxed survivors, ALIGNN: Spearman 0.40) and undershoots
  3-4 eV targets (4 eV -> mean 2.2 eV);
- validity at matbench sizes is ~45% for the base model too (88% at MP20 sizes), so the fine-tune
  did not cause it;
- the fine-tune is far more novel than the base model (72% vs 19% vs matbench) and less stable.
Also corrects the stage-4 numbers above: MP2020 corrections double count on CHGNet energies and
are now off by default.
