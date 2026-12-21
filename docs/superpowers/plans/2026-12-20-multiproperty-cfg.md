# Multi-property conditional generation: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Zatom-1-L conditions on any subset of five independent properties: `band_gap`,
`e_above_hull`, `formation_energy_per_atom`, `chemical_system` and `required_elements`. It
supports shared or per-property guidance and excluded elements, and trains in one full fine-tune
from the `fullft_bandgap` epoch-9 checkpoint.

**Architecture:** The band gap module is generalised into a per-property module: an embedder,
zero-initialised per-block projections and an output projection, registered by name. Each module
then gets parameter names `{name}_embedder.*`, `{name}_block_proj.*` and `{name}_output_proj.*`,
so epoch-9 band gap keys load unchanged. Sampling replicates the batch once per guidance "copy"
(conditioning state). The outputs are combined linearly, with weights summing to 1.

**Tech stack:** PyTorch, Lightning, Hydra and PyG, inside the Shifter image
`registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1`.

**Spec:** `docs/superpowers/specs/2026-12-20-multiproperty-cfg-design.md` (read it first).

## Global constraints

- Work on branch `multiprop-cfg` in `/global/u1/g/gautama/projects/zatom`. Never touch the
  worktree `$SCRATCH/zatom_eval_wt`: job 63508289 runs from it.
- There is no bare `python` on login nodes. Every command is
  `shifter --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1 --env=PROJECT_ROOT=$PWD python ...`
  (abbreviated `$PY` below). Tests run as `$PY -m pytest <file> -q`.
- Property names are exact: `band_gap`, `e_above_hull`, `formation_energy_per_atom`,
  `chemical_system`, `required_elements`.
- Null encoding: NaN for scalars; an all-zero multi-hot for element sets. A null embeds to exactly
  zero.
- Element multi-hot width = `model.architecture.max_num_elements` (100). Index = atomic number Z.
- Dropout: each property p = 0.1 independently. Joint drop p = 0.1 per sample, which nulls every
  property *and* the dataset token. The dataset token's own 0.1 dropout is unchanged.
- Shared guidance: `v = v_∅ + s·(v_S − v_∅)`. Per-property guidance:
  `v = v_S + Σ_{i∈S}(s_i − 1)(v_S − v_{S∖i})`, where `v_{S∖i}` keeps the dataset token, except
  when `S = {i}`, where `v_{S∖i} = v_∅`. `∅` nulls every property, the dataset token and the
  spacegroup.
- Scalar standardisation: `e_above_hull` and `formation_energy_per_atom` use (x − shift)/scale
  with MP20 train-split statistics. `band_gap` uses shift 0, scale 1, which is what it effectively does today.
- `band_gap` labels come from matbench `y[:, 4]` (de-normalised, existing path) for matbench
  samples, and from MP20 `all.csv` for MP20 samples.
- Training data: matbench_mp_gap train (`val_holdout_fraction 0.05`, `niggli: true`) plus the
  MP20 train split (first 27,138 rows) at its natural ratio, concatenated as `joint_datamodule.py`
  already does (my call; the spec left the ratio to the builder).
- No sbatch without explicit user approval. The plan ends at "ready to submit".
- Commit after every task, on `multiprop-cfg`.

## Review focus

1. **Unknown element symbol** in `--cond chemical_system=Li-Xx` (or a lowercase symbol): expect a
   clear `ValueError` naming the bad symbol. Test in Task 7.
2. **Required elements not inside the exact chemical system**, both set: expect a warning, and
   generation proceeds. Test in Task 7.
3. **An excluded element that is also required, or in the chemical system:** expect a
   `ValueError` (a contradiction that cannot be satisfied). Test in Task 5.
4. **A per-property guidance dict naming a property that isn't set:** expect a `ValueError`, not a
   silently ignored scale. Test in Task 5.
5. **Initialising from epoch 9 must not inherit its training state.** Its Timer (11 h used) and
   epoch counters must not be restored, or the new run would stop at once. A requeued run must
   still resume from its own step checkpoint. Test in Task 6.

---

### Task 0: Bring the eval code onto the branch

**Files:** merge only.

- [ ] **Step 1:** `git merge --no-ff eval-fullft -m "merge: eval pipeline into multiprop-cfg"`.
  Expected: no conflicts. `eval-fullft` branched from `bandgap-fullft` and only touches
  `scripts/eval_bandgap/`, `scripts/perlmutter/regular/eval_mg_matbench.sh` and `docs/plans/diag/`.
- [ ] **Step 2:** `$PY -m pytest tests/predeploy/test_t1_fullft.py -q`. Expected: 8 passed.

### Task 1: Property embedders

**Files:**
- Create: `zatom/models/architectures/transformer/property_embedders.py`
- Modify: `zatom/models/architectures/transformer/band_gap_embedder.py` (becomes a thin subclass)
- Test: `tests/predeploy/test_t1_property_embedders.py`

**Interfaces (produces):**
- `ScalarPropertyEmbedder(hidden_size: int, dropout_prob: float = 0.1, shift: float = 0.0, scale: float = 1.0)`
  with attribute `mlp`, the same `Sequential(Linear(1,H), SiLU, Linear(H,H))` as today.
- `ElementSetEmbedder(hidden_size: int, num_elements: int = 100, dropout_prob: float = 0.1)` with
  `mlp = Sequential(Linear(num_elements,H), SiLU, Linear(H,H))`.
- Both have `forward(x: Tensor, train: bool, force_uncond: bool = False, drop_mask: Tensor | None = None) -> Tensor  # (B, H)`.
  `x` is `(B,)` for scalars or `(B, num_elements)` for sets. `drop_mask` is `(B,)` bool, extra samples to null, OR-ed with the embedder's own random dropout.
- Both have `is_null(x: Tensor) -> Tensor  # (B,) bool`: NaN for scalars, all-zero for sets.
- `BandGapEmbedder(hidden_size, dropout_prob=0.1)` subclasses `ScalarPropertyEmbedder` with shift 0 and scale 1.
  Its state-dict keys stay `mlp.0.weight` etc.

- [ ] **Step 1: Write failing tests**
  - `test_null_embeds_to_exact_zero`: NaN scalar, or an all-zero set, gives `torch.equal(out, zeros)` with `train=False`.
  - `test_drop_mask_nulls_selected_rows`: `drop_mask=[True, False]` gives row 0 zero and row 1 nonzero, with `dropout_prob=0`.
  - `test_standardisation_applied`: `ScalarPropertyEmbedder(..., shift=1.0, scale=2.0)(tensor([3.0]))` equals `mlp(tensor([[1.0]]))`.
  - `test_band_gap_embedder_keys_unchanged`: `set(BandGapEmbedder(8).state_dict()) == {"mlp.0.weight","mlp.0.bias","mlp.2.weight","mlp.2.bias"}`.
  - `test_set_embedder_distinguishes_sets`: `{Li,O}` and `{Fe,O}` give different embeddings.
- [ ] **Step 2:** Run. Expected: FAIL (import error).
- [ ] **Step 3:** Implement both classes in `property_embedders.py`. Reduce `band_gap_embedder.py` to the subclass.
- [ ] **Step 4:** Run the new tests and `test_t1_fullft.py`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: generic scalar and element-set property embedders`.

### Task 2: Per-property conditioning in the trunk

**Files:**
- Modify: `zatom/models/architectures/transformer/transformer_module.py` (constructor `:100-150`,
  projection creation `:325-334`, forward `:472-557`)
- Modify: `zatom/models/architectures/tft.py:97,154` (pass `property_embedders` through)
- Test: `tests/predeploy/test_t1_multiprop.py`

**Interfaces:**
- Consumes: Task 1 embedders.
- Produces, on the `TransformerModule` constructor:
  - new args `property_embedders: dict[str, nn.Module] | None = None`, `property_per_block: bool = False`,
    `property_output: bool = False` and `joint_drop_prob: float = 0.0`;
  - the old `band_gap_embedder`/`band_gap_input`/`band_gap_per_block`/`band_gap_output` still
    work. When `band_gap_embedder` is given, it becomes `property_embedders={"band_gap": ...}` with
    flags taken from `band_gap_*`;
  - `property_input` is always on for new configs;
  - per property `name`, the module registers `{name}_embedder`, `{name}_block_proj`
    (`ModuleList` of `num_layers` bias-free zero-init `Linear(H,H)`) and `{name}_output_proj`
    (bias-free zero-init `Linear(H,H)`).
- Produces: attribute `self.property_names: list[str]`, in config order.
- Forward reads `feats[name]` for each name present.
- Training: `drop_all = rand(B) < joint_drop_prob` is drawn once and passed as `drop_mask` to every
  embedder. The dataset token gets
  `dataset_embedder(dataset_idx, train, force_drop_ids=(drop_all | (rand(B) < dataset_embedder.dropout_prob)).long())`.
- Per-block `layer_cond[k] = Σ_name {name}_block_proj[k](emb_name)` (masked by `real_mask`).
  Output adds `Σ_name {name}_output_proj(emb_name)`.

- [ ] **Step 1: Write failing tests.** Use a tiny cfg built from `compose_cfg(["experiment=multiprop"])`
  (created in Task 6; until then build the module directly with all five embedders,
  `property_per_block=True`, `property_output=True`).
  - `test_zero_init_matches_model_without_properties`: same seed and inputs, with and without the property modules: outputs `torch.allclose(atol=0)`.
  - `test_null_property_adds_nothing`: randomise every projection; feeding all nulls equals omitting the feats keys.
  - `test_each_property_alone_changes_output` (parametrised over the five names).
  - `test_properties_are_independent`: with projections randomised, capture `embed_cond_sum`, `layer_cond` and the output-projection term via hooks. With A and B set, each term equals (A alone) + (B alone) − (neither). Setting B never changes A's embedding.
  - `test_joint_drop_nulls_properties_and_dataset_token`: `joint_drop_prob=1.0`, training mode: every embedder output is zero, and the dataset embedder receives label 0.
  - `test_band_gap_keys_unchanged_for_fullft_config`: `compose_cfg(["experiment=fullft_bandgap"])` model state-dict keys equal those on commit `e2b7a60` (compare against the key list saved by the test from a fresh build of the old config: expect `band_gap_embedder.mlp.*`, `band_gap_block_proj.{0..15}.weight`, `band_gap_output_proj.weight`).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement as described in Interfaces.
- [ ] **Step 4:** Run `test_t1_multiprop.py`, `test_t1_fullft.py` and `test_t1_property_embedders.py`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: per-property residual conditioning in the trunk with joint dropout`.

### Task 3: Labels: MP20 properties, element sets, required-element subsets

**Files:**
- Create: `zatom/data/components/property_labels.py`
- Modify: `zatom/data/joint_datamodule.py`. Add `props` (NaN `(1,3)`) in
  `global_property_custom_transform`. Give the three `Matbench(...)` constructions
  (`:631-650`) a transform that adds the same NaN `props`. Wrap the MP20 transform so it fills
  `props` from the CSV.
- Modify: `zatom/models/zatom.py:545-560` (dense batch)
- Data: download `all.csv` to `data/mp_20/raw/all.csv` (Hugging Face `chaitjo/MP20_ADiT`, `raw/all.csv`, ~135 MB).
- Test: `tests/predeploy/test_t1_property_labels.py`

**Interfaces (produces):**
- `PROP_COLUMNS = ("band_gap", "e_above_hull", "formation_energy_per_atom")`, the column order of `props`.
- `load_mp20_props(csv_path: str) -> dict[str, torch.Tensor]  # material_id -> (3,) float32`.
- `mp20_props_transform(data: Data, table: dict) -> Data` sets `data.props = table[data.id].view(1,3)`.
  It raises `KeyError` if an id is missing.
- `element_multihot(atom_types: Tensor, real_mask: Tensor, num_elements: int) -> Tensor  # (B, num_elements) float`.
  Pad and mask tokens are excluded.
- `sample_required_subset(multihot: Tensor, generator: torch.Generator | None = None) -> Tensor`
  draws per row a subset size k uniform in 1..n_elements, then k elements uniformly.
- Dense batch keys added in `zatom.py`: `band_gap` (matbench path as today, else `props[:,0]`),
  `e_above_hull`, `formation_energy_per_atom`, `chemical_system` and `required_elements`.
  `required_elements` is resampled on every call.

- [ ] **Step 1: Write failing tests**
  - `test_mp20_csv_covers_every_processed_id`: every `id` in `data/mp_20/processed/mp20.pt` is a key of `load_mp20_props(...)`.
  - `test_mp20_props_match_csv`: for `mp-1221227`, props ≈ `(0.2133, 0.0430, -1.6375)` (atol 1e-3).
  - `test_mixed_batch_collates`: one batch from a ConcatDataset of 2 matbench and 2 MP20 samples collates, and `batch.props.shape == (4, 3)`.
  - `test_matbench_band_gap_unchanged`: the dense-batch `band_gap` for matbench samples equals the value the old code path produced.
  - `test_required_is_nonempty_subset`: over 200 draws, each row is a subset of its multi-hot and non-empty; for a 3-element row, every size 1..3 appears.
  - `test_multihot_ignores_padding_and_mask`: pad index 0 and `mask_token_index` never set a bit.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Download the CSV, then implement.
- [ ] **Step 4:** Run the new tests plus `test_t1_fullft.py`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: MP20 property labels, element sets and required-element subsets` (the CSV is data and stays untracked).

### Task 4: Standardisation statistics

**Files:**
- Create: `scripts/multiprop/mp20_label_stats.py` (prints mean and std of `e_above_hull` and `formation_energy_per_atom` over MP20 rows 0..27137)

- [ ] **Step 1:** Run it. Record the four numbers (expect roughly 0.017/0.023 and −1.2/1.0).
- [ ] **Step 2:** Paste them into the Task 6 config as `shift`/`scale`. Commit the script with the numbers in its docstring.

### Task 5: Guidance and excluded elements at sampling

**Files:**
- Create: `zatom/models/architectures/guidance.py`
- Modify: `zatom/models/architectures/tft.py`:
  - copy every name in `self.model.property_names` from `x_1` into `_feats` (replacing the `band_gap` special case at `:385`);
  - `sample()` at `:735` and the CFG block at `:804-825` build copies from a `GuidancePlan`;
  - `forward_with_cfg` (in `transformer_module.py:734-800`) combines K copies with weights;
  - `_step` at `:658` applies `excluded_elements`.
- Modify: `zatom/models/zatom.py:1271` (`sample_and_decode`)
- Test: `tests/predeploy/test_t1_guidance.py`

**Interfaces (produces):**
- `GuidancePlan(copies: list[dict[str, bool]], null_dataset: list[bool], weights: list[float])`.
  `copies[k][name]` is True when property `name` is kept in copy k. Weights sum to 1.
- `make_plan(set_props: list[str], cfg_scale: float | dict[str, float]) -> GuidancePlan`:
  - a float gives the shared mode: copies `[S, ∅]`, weights `[s, 1−s]`, `∅` with `null_dataset=True`;
  - a dict gives the per-property mode: copies `[S, S∖i₁, …]`, weights `[1+Σ(s_i−1), −(s_i−1)…]`.
    `S∖i` has `null_dataset=(len(S)==1)`;
  - raises `ValueError` for dict keys not in `set_props`, or for a dict missing a set property.
- `TFT.sample(batch, steps=100, cfg_scale: float | dict = 2.0, use_cfg=True, conditions: dict[str, Tensor] | None = None, excluded_elements: list[int] | None = None, ...)`.
  `batch["band_gap"]` still works as `conditions={"band_gap": ...}`.
- `ZatomLitModule.sample_and_decode(..., cfg_scale: float | dict = 0.0, band_gap=None, conditions=None, excluded_elements=None)`.
- Excluded elements: in `_step`, set `out_batch["atom_types"][..., excluded] = -inf` before
  `atom_types_interpolant.step`. Also redraw initial noise tokens that hit an excluded element.
  Raise `ValueError` if an excluded Z is set in `chemical_system` or `required_elements`.

- [ ] **Step 1: Write failing tests** (tiny model, CPU, 3 steps)
  - `test_shared_band_gap_only_equals_old_cfg`: with fixed seed and noise, `sample(conditions={"band_gap": g}, cfg_scale=3.0)` equals a manual `v_∅ + 3(v_S − v_∅)` built from two direct `forward` calls. Null `dataset_idx` and `spacegroup` in the `∅` call, as today's code does.
  - `test_per_property_single_equals_shared`: `cfg_scale={"band_gap": 3.0}` gives the same sample as `cfg_scale=3.0`.
  - `test_pass_counts`: wrap `model.forward` and record the input batch size per step: shared with 3 set properties is 2B; per-property with 3 set is 4B.
  - `test_plan_weights_sum_to_one` (parametrised over modes and |S| = 1..5).
  - `test_guidance_dict_with_unset_property_raises` (Review focus 4).
  - `test_excluded_elements_never_sampled`: excluding Z = 8 and 26 means no 8 or 26 in the outputs over 4 samples.
  - `test_excluded_in_chemical_system_raises` (Review focus 3).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the new tests and every `tests/predeploy/test_t1_*.py`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: shared and per-property guidance, and excluded elements`.

### Task 6: Experiment config, checkpoint loading, freezing

**Files:**
- Create: `configs/experiment/multiprop.yaml`. Defaults: `fullft_bandgap`, then:
  - `mp20.proportion: 1.0`;
  - `model.architecture.band_gap_embedder: null`;
  - `model.architecture.property_embedders` with five entries (`band_gap`: `ScalarPropertyEmbedder`, shift 0, scale 1; two scalars with Task 4 stats; two `ElementSetEmbedder`s with `num_elements: ${model.architecture.max_num_elements}`), all with `dropout_prob: 0.1`;
  - `multimodal_model.property_per_block: true`, `property_output: true`, `joint_drop_prob: 0.1`.
  The architecture config needs the `property_embedders: null` default added to `configs/model/architecture/tft_{80M,160M,300M}.yaml`.
- Modify: `zatom/models/zatom.py:1608-1614`. Build `newly_added` as
  `.lora_A.`, `.lora_B.` plus, for each name in `property_names`, `{name}_embedder.`, `{name}_block_proj.` and `{name}_output_proj.`.
- Modify: `configs/callbacks/` (a `multiprop.yaml` reusing `fullft_bandgap`'s `freeze_unused_heads`).
- Test: append to `tests/predeploy/test_t1_multiprop.py`.

- [ ] **Step 1: Write failing tests**
  - `test_every_trainable_weight_gets_a_gradient` (copy the fullft version; use a batch that sets all five properties).
  - `test_epoch9_checkpoint_loads_with_only_new_modules_missing` (`tiny=False`; skip if `$SCRATCH/zatom_eval/ckpts/fullft_e9.ckpt` is absent): band gap weights equal the checkpoint's exactly; missing keys are only the 4 new properties' modules (21 tensors each: embedder 4, block proj 16, output proj 1; 84 total); no unexpected keys.
  - `test_init_from_epoch9_does_not_restore_training_state` (Review focus 5): build with `pretrained_ckpt_path=<e9>` and an empty `ckpt_path` dir: global step 0, epoch 0, and the Timer's elapsed time is 0. With a step checkpoint present in `ckpt_path`, `find_latest_step_checkpoint` picks it over e9.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement the config and the load-guard change.
- [ ] **Step 4:** Run all `tests/predeploy/`. Expected: all pass, except tests already skipped today.
- [ ] **Step 5:** Commit: `feat: multiprop experiment config and checkpoint loading`.

### Task 7: Generation CLI and scoring

**Files:**
- Modify: `scripts/eval_bandgap/generate_conditional.py`:
  - `--cond NAME=VALUE` (repeatable; element sets as `Li-Fe-O`);
  - `--guidance S` or `--guidance NAME=S` (repeatable);
  - `--exclude Pb-Cd`;
  - `--targets`/`--cfg-scale` kept as aliases for band gap only;
  - `--experiment multiprop`;
  - add the new modules to `new_modules`;
  - the manifest gets one column per set property.
- Create: `scripts/eval_bandgap/score_conditions.py`:
  - `chemical_system` exact match;
  - `required_elements` containment;
  - formation energy via ALIGNN `mp_e_form_alignn` (run in `/pscratch/sd/g/gautama/envs/alignn1`, like `predict_bandgap.py`);
  - writes `manifest_conditions.csv`.
- Modify: `scripts/eval_bandgap/run_eval_resumable.sh`: an optional stage `conditions` after `megnet`, run when the manifest has condition columns.
- Modify: `docs/plans/diag/candidate_hits.py`. A structure is on target only if it is on target in every property the set conditioned on (band gap within 0.5 eV and non-metallic, as now; `chemical_system` exact match; `required_elements` all present; `formation_energy_per_atom` within 0.1 eV/atom of target by ALIGNN; `e_above_hull` judged by the existing metastable flag).
- Test: `tests/predeploy/test_t1_generate_cli.py`

**Interfaces (produces):** `parse_conditions(conds: list[str], guidance: list[str]) -> tuple[dict[str, float | list[int]], float | dict[str, float]]`
in `generate_conditional.py`.

- [ ] **Step 1: Write failing tests**
  - `test_parse_scalar_and_sets`: `["band_gap=3", "chemical_system=Li-Fe-O"]` gives `{"band_gap": 3.0, "chemical_system": [3, 26, 8]}`.
  - `test_unknown_element_raises` (Review focus 1): `Li-Xx` and `li-O` raise `ValueError` naming the symbol.
  - `test_required_outside_chemical_system_warns` (Review focus 2): `pytest.warns(UserWarning)`.
  - `test_guidance_shared_and_per_property`: `["5"]` gives 5.0; `["band_gap=5","e_above_hull=2"]` gives a dict.
  - `test_out_of_range_scalar_warns`: `e_above_hull=0.5` (outside 0–0.08 training range) warns.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests, then a real check on the epoch-9 checkpoint (login GPU, band gap only):
  `$PY scripts/eval_bandgap/generate_conditional.py --ckpt $SCRATCH/zatom_eval/ckpts/fullft_e9.ckpt --experiment fullft_bandgap --cond band_gap=4 --guidance 5 --num-per-target 8 --batch-size 8 --num-nodes-file data/mp_20/num_nodes.pt --out-dir /tmp/claude-114577/s/655380895277/scratchpad/cli_check`.
  Expected: 8 CIFs and a manifest with a `band_gap` column.
- [ ] **Step 5:** Commit: `feat: multi-property generation CLI and condition scoring`.

### Task 8: Launchers, smoke run, pre-deploy gate

**Files:**
- Create: `scripts/perlmutter/regular/smoke_multiprop.sh` and
  `scripts/perlmutter/regular/finetune_ddp_tft_multiprop.sh`. These are copies of the `fullft_bandgap`
  pair with `experiment=multiprop`, names `multiprop_*`, checkpoint pattern `multiprop-epoch@*`
  (set `callbacks.model_checkpoint.filename` in the config accordingly), and the run-state file
  `multiprop_${SLURM_JOB_ID}.env`.
  `PRETRAINED_CKPT_PATH` is the CFS copy of the epoch-9 checkpoint.

- [ ] **Step 1:** Login-node smoke run on 1 GPU: batch size 1, `trainer.max_steps=4`, with periodic checkpointing on. Expected: the loss logs both
  `val_matbench/loss` and `val_mp20/loss`; checkpoints are written; the test loop runs.
- [ ] **Step 2:** Resume test: rerun from the step-4 checkpoint to step 8. Expected: it resumes and does not restart from epoch 9.
- [ ] **Step 3:** Record peak GPU memory from Step 1. Expect it close to `fullft_bandgap`'s 64.6 GiB per GPU at batch 8. If it's above 75 GiB, stop and report.
- [ ] **Step 4:** `bash scripts/perlmutter/predeploy.sh`. Expected: everything passes, and `.predeploy_ok` equals HEAD.
- [ ] **Step 5:** Commit the launchers. Push `multiprop-cfg`. **Stop: ask the user to approve the
  sbatch smoke run and the chained full run** (overrun, as before).
