# Multi-property conditional generation for Zatom-1-L: design

Status: approved by the user (2026-12-20)

## Intent

The full fine-tune `fullft_bandgap` (branch `bandgap-fullft`, best checkpoint epoch 9, step 1580)
showed that per-property residual conditioning with classifier-free guidance (CFG) works for band gap.
At guidance 5, predicted gap tracks the target with Spearman 0.73 (ALIGNN) and 0.74 (MEGNet), slope
1.08, against MatterGen's 0.54 (see `docs/plans/diag/eval_summary.md` on branch `eval-fullft`).
Its weakness is structure quality. Per 1000 generated, it gives about 38 novel, metastable,
on-target candidates against MatterGen's 134.

This project generalises the band gap conditioning to **several properties at once, each
independent**. Any property can be set or left unset at sampling, and an unset property's module
contributes nothing, exactly as a NaN band gap does today. The point is scalability: the user
plans to add more conditions over time (dielectric constant and transport proxies are candidates),
each as one more module, without redesigning or retraining from scratch.

## First version: five properties

| Property | Kind | Training labels |
|---|---|---|
| `band_gap` (eV) | scalar | matbench_mp_gap (~106k) and MP20 |
| `e_above_hull` (eV/atom) | scalar | MP20 only |
| `formation_energy_per_atom` (eV/atom) | scalar | MP20 only |
| `chemical_system` (exact set of elements) | multi-hot over elements | every structure (computed from its composition) |
| `required_elements` (must contain these, others free) | multi-hot over elements | every structure: a random non-empty subset of its own elements, resampled each time it is seen |

MP20 labels come from the public `all.csv` already used by `zatom/data/components/mp20_dataset.py`
(Hugging Face `chaitjo/MP20_ADiT`, `raw/all.csv`). It has columns `material_id`,
`formation_energy_per_atom`, `band_gap`, `e_above_hull` and `elements`, with no missing values in
45,229 rows. Its `material_id`s match the `id`s in our processed `data/mp_20/processed/mp20.pt`
(checked on the first rows; the builder should verify all of them match). Matbench structures have no Materials Project ID, so
they carry only band gap, chemical system and required elements. Everything else is marked missing.

Known data limits, to be stated in results:
- MP20 was filtered to near-stable structures. `e_above_hull` spans only 0–0.08 eV/atom (median
  0.003; 45% exactly 0). The model can learn "more vs less stable within the near-stable band", but
  never sees what an unstable label looks like. Its value is pushing samples toward 0.
- The `e_above_hull` and `formation_energy_per_atom` labels exist only at ≤20 atoms.
- Training labels are Materials Project DFT values with MP2020 corrections. Our evaluation
  measures energy above hull with raw CHGNet, so "ask for 0.02" will not map one-to-one onto what we measure.

## Decided by the user

1. **Every property gets its own CFG and is independent.** An unset property nulls out: its embedding
   is zero, so it adds nothing to the input, the per-block injections or the output.
2. **Each property's module copies the band gap pipeline**:
   - an embedder;
   - addition to the input conditioning (`embed_cond_sum`);
   - one zero-initialised, bias-free `Linear(hidden, hidden)` before each of the 16 trunk blocks;
   - one zero-initialised, bias-free output projection added to `h_out` before the decoders;
   - CFG dropout in training.
   See `transformer_module.py` (`band_gap_per_block`, `band_gap_output`) and `band_gap_embedder.py`.
3. **Train all properties together in one run, with the whole model trainable** (as in
   `fullft_bandgap`), not one embedder at a time. Missing labels are handled by the null mechanism,
   so datasets with different label coverage are mixed in one run.
4. **Future properties are added by a short top-up run.** A new zero-initialised module leaves
   existing behaviour unchanged until trained. The top-up fine-tunes the whole model and keeps
   training on the existing labels, so earlier properties don't degrade.
5. **Both guidance modes ship in the first version, and they work on the same trained model**:
   - **Shared strength** (default). `v = v_∅ + s · (v_S − v_∅)`, where `S` is the set of properties
     the user set and `∅` means all null. That's 2 forward passes per step regardless of how many
     properties are set. With only band gap set, this must reproduce today's band gap CFG exactly.
   - **Per-property strength.** `v = v_S + Σ_{i∈S} (s_i − 1) · (v_S − v_{S∖i})`, where `v_{S∖i}` has
     only property `i` nulled. That's 1 + |S| passes per step. The term `v_S − v_{S∖i}` is property
     `i`'s guidance given the others are held fixed. With one property set, it reduces to the
     shared form, which must be checked by a test. *(My call: the user asked for per-property
     strengths. This particular formula is my choice because it only queries states the training
     dropout covers often.)*

6. **The null baseline `∅` keeps today's behaviour.** Today's CFG nulls more than the band gap.
   The unconditional half also sets the dataset token (`dataset_idx`, crystal vs molecule) to its
   null class 0, and `spacegroup` to 0 (`tft.py:804-823`). So `v_∅` nulls every property *and*
   the dataset token (and spacegroup, as today). Consequences:
   - the joint "drop everything" in training also drops the dataset token, so the `v_∅` state
     is well covered (about 10% of samples);
   - in per-property mode, `v_{S∖i}` nulls only property `i` and keeps the dataset token, except
     when `S = {i}`, where `v_{S∖i}` is `v_∅`. This keeps the one-property equivalence with shared
     mode and with today's band gap CFG;
   - band-gap-only results stay comparable like for like with `fullft_mp20_cfg*`.
   Guidance therefore also strengthens "be a crystal" as a side effect, as it already does.

## My calls (the user can override)

- **Starting point:** the `fullft_bandgap` epoch-9 checkpoint
  (`$SCRATCH/zatom_eval/ckpts/fullft_e9.ckpt`; a copy is on CFS under
  `zatom_checkpoints/finetune_fm/fullft_bandgap_arch-tft_160M_2026-12-10_18-53-49/`). Its band gap
  weights must load unchanged; only the new properties' modules may be missing at load.
- **Chemical system** means the exact element set (the structure contains those elements and no
  others), as in MatterGen. It's encoded as a multi-hot vector over the model's element vocabulary,
  then an MLP of the same shape as the scalar embedder's, with input width = vocabulary size.
  "No elements" means unset. "Must include Li, others free" is the separate `required_elements`
  property (added by the user after review). It uses the same encoding and module shape as `chemical_system`, and
  is trained on random non-empty subsets of each structure's elements (subset size uniform from 1 to
  the element count, then elements chosen uniformly; my call). Setting both is allowed; a required
  set that isn't contained in the exact set is the user's contradiction, and the sampler should warn.
- **Scalar normalisation:** the new scalars are standardised (shift and scale from training-set
  statistics, stored with the model) before their embedder, because `e_above_hull` lives on a
  0–0.08 scale that a raw `Linear(1, ·)` barely sees. Band gap keeps its current handling, so the
  epoch-9 weights stay valid.
- **Dropout:** each property is dropped independently, plus a joint "drop everything" with
  p = 0.1 per sample, which also nulls the dataset token (decision 6). The dataset token's own
  existing dropout (0.1) stays as it is.
  - Revised 2026-12-21 after the final review: band gap, energy above hull and formation energy
    drop with p = 0.3; chemical system and required elements with p = 0.5. At the original 0.1
    for every property, single-property states were rare (band gap only on ~0.8% of matbench
    samples; energy above hull only about twice per epoch), so shared guidance with one property
    set would query states training almost never produced. Now band gap only is ~16% of matbench
    samples, and each numeric property is still used as a condition ~63% of the time.
- **Training data mix:** matbench_mp_gap train split plus the MP20 train split. MP20 uses its
  existing indices in `joint_datamodule.py` (first 27,138 rows train, next 9,046 val, rest test).
  Validation tracks both. The builder picks the sampling ratio so that MP20 is neither swamped nor
  overweighted; roughly 1:1 per step is my starting guess.
- **Code shape:** generalise the band gap code into a per-property conditioner (one module per
  property name, e.g. an `nn.ModuleDict`), configured from a list in the experiment config, so
  adding a property is a config entry plus its label source. Old `band_gap_*` checkpoint keys must
  still load, by key remapping or by keeping band gap's parameter names.
- **Same trainer setup as `fullft_bandgap`:** LR 1e-4, the same `FreezeModules` callback for unused
  auxiliary heads, batch 8 × 16 accumulation, 11 h budget on 4 GPUs, under the `overrun` QOS with
  requeue. Submitting needs the user's explicit approval.

## Goals

- One checkpoint that conditions on any subset of the four properties, with both guidance modes.
- Band gap control does not regress. With only band gap set, at guidance 5 and MP20 sizes, Spearman stays
  ≥ ~0.7 on both predictors through the existing pipeline.
- Setting `e_above_hull = 0` raises the metastable and S.U.N. rates over the band-gap-only model at
  the same band gap targets. This is the quality gap the project is partly for.
- Chemical system is respected. Report the fraction of valid structures whose element set exactly
  matches the request.
- Formation energy tracks its target. Report slope, R² and Spearman against ALIGNN's `mp_e_form_alignn`
  (available in the `alignn1` env).
- Adding a fifth property later is a config entry, a label source and a top-up run, with no
  architecture change.

- **Excluded elements (sampler only, no training; user-approved).** A list of elements that
  can never be drawn. Their atom-type logits are set to −inf at every unmasking step. Works with or
  without any conditioning.

## Non-goals (this version)

- RL or reward fine-tuning. That's a separate project that comes next, built on the band-gap model.
- Dielectric constant, effective mass, Seebeck and other later properties.
- Stability or formation-energy labels for large (>20 atom) structures.
- Pinning atoms to an element during sampling (GACE-style inpainting): a possible later sampler option, and a
  baseline for `required_elements`.
- Training on Alex-MP-20 (MatterGen's ~600k-structure set). Planned as stage 2: a top-up of the v1
  model once v1 is verified, plus a novelty check against Alexandria.

## Anti-goals (failure even if it runs)

- An unset property that isn't truly neutral, i.e. a nonzero contribution from a null embedding anywhere.
- A sampler that queries conditioning states the training dropout almost never produced.
- Band gap control quietly regressing because the new properties dominate training.
- The epoch-9 band gap weights not loading, or being re-initialised.

## Evaluation (extends the existing pipeline in `scripts/eval_bandgap/`, branch `eval-fullft`)

- `generate_conditional.py` takes any subset of properties and either a shared guidance strength or one
  per property. The CLI shape is the builder's call, e.g. `--cond band_gap=3.0 --cond chemical_system=Li-Fe-O`.
  NaN or absence means unset.
- New scoring: formation energy (ALIGNN `mp_e_form_alignn`) and a chemical-system exact-match rate.
  Energy above hull is already computed (CHGNet relaxation, then MP hull).
- First sets to run:
  1. band gap only, compared with `fullft_mp20_cfg5`, to check for regression;
  2. `e_above_hull = 0` alone;
  3. band gap targets plus `e_above_hull = 0`;
  4. a few chemical systems, and a few required-element sets (e.g. Li alone), the latter reporting the fraction containing every required element;
  5. formation-energy targets;
  6. one combined three-property set, in both guidance modes.
- Report candidates (valid, unique, novel vs matbench and MP20, metastable, and on target in every
  set property) per generated structure, as in `docs/plans/diag/candidate_hits.py`.

## Testing (before any sbatch)

Extend the pre-deploy suite the way `tests/predeploy/test_t1_fullft.py` covers band gap. Per property:
- zero-init means outputs are identical to the epoch-9 model at initialisation;
- a null input adds exactly nothing;
- each property alone changes the output once its projections are nonzero;
- properties are independent, so nulling one leaves the others' contributions unchanged;
- every trainable weight gets a gradient under the configured freezing;
- the epoch-9 checkpoint loads with only the new modules missing.

Sampler tests:
- shared mode with only band gap set equals today's CFG;
- per-property mode with one property set equals shared mode;
- the number of forward passes is 2 (shared) or 1 + |S| (per-property).

Then a login-node smoke run (bs 1, a few steps, plus a resume test), as done for `fullft_bandgap`,
and the `.predeploy_ok` gate.

## Left to the builder

The exact module and class names, the CLI syntax, the data-mixing mechanism and ratio, how missing
labels are carried through batches (NaN, plus an empty multi-hot for chemical system), and the
order of implementation.
