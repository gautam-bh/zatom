#!/bin/bash
# Generate band gap-conditioned structures with MatterGen's dft_band_gap model and push them through
# the same eval pipeline as Zatom (stages 2-5). Resumable: rerun the same command after a crash.
#   - generation runs in CHUNK-sized mattergen-generate calls into raw/<chunk>.tmp, renamed to
#     raw/<chunk> only on success; finished chunks are skipped.
#   - each later stage leaves a .done_<stage> marker only on exit 0 and is skipped if present.
#     (A stage killed midway reruns from its start; mlff_relax.py is the long one.)
# Usage (login node, in tmux):
#   bash scripts/eval_bandgap/run_mattergen_eval.sh <set> <guidance> <num_per_target> <target eV|none> ...
# "none" = unconditional (guidance 0). Env: CHUNK (default 16), MG_MODEL (default dft_band_gap).
set -u
SET=$1; GUID=$2; NPT=$3; shift 3; TARGETS="$@"
REPO=/global/u1/g/gautama/projects/zatom
E=/pscratch/sd/g/gautama/zatom_eval; D=$E/$SET
IMG=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1
MGENV=/pscratch/sd/g/gautama/envs/mattergen
CHUNK=${CHUNK:-16}; MG_MODEL=${MG_MODEL:-dft_band_gap}
export HF_HOME=/pscratch/sd/g/gautama/hf_cache
mkdir -p $D/raw; cd $REPO
log() { echo "[$(date +%F' '%T)] $*"; }
stage() {  # stage <name> <cmd...>: run unless done, mark done on success, abort on failure
  local name=$1; shift
  if [ -e $D/.done_$name ]; then log "skip $name (done)"; return; fi
  log "start $name"; "$@"; local rc=$?
  if [ $rc -ne 0 ]; then log "FAILED $name (exit $rc)"; exit $rc; fi
  touch $D/.done_$name; log "done $name"
}

# ---- stage 1: generation, chunked ----
for t in $TARGETS; do
  nchunks=$(( (NPT + CHUNK - 1) / CHUNK ))
  for ((k = 0; k < nchunks; k++)); do
    c=t${t}_c$(printf %03d $k); out=$D/raw/$c
    [ -e $out/generated_crystals_cif.zip ] && continue
    bs=$(( k == nchunks - 1 ? NPT - k * CHUNK : CHUNK ))
    seed=$(( 1000 * k + ${#t} * 7 + $(echo $t | tr -dc 0-9 | sed 's/^0*//;s/^$/0/') ))
    rm -rf $out.tmp; mkdir -p $out.tmp
    if [ "$t" = none ]; then props=(); g=0; tb=null
    else props=(--properties_to_condition_on="{'dft_band_gap': $t}"); g=$GUID; tb=$t; fi
    echo "{\"target_bandgap\": $tb, \"guidance\": $g, \"seed\": $seed, \"model\": \"$MG_MODEL\"}" > $out.tmp/chunk_meta.json
    log "generate $c ($bs structures, guidance $g, seed $seed)"
    $MGENV/bin/mattergen-generate $out.tmp --pretrained-name=$MG_MODEL --batch_size=$bs --num_batches=1 \
      "${props[@]}" --diffusion_guidance_factor=$g --record_trajectories=False --seed=$seed \
      > $out.tmp/generate.log 2>&1
    rc=$?
    if [ $rc -ne 0 ] || [ ! -e $out.tmp/generated_crystals_cif.zip ]; then
      log "FAILED generate $c (exit $rc), see $out.tmp/generate.log"; exit 1; fi
    mv $out.tmp $out
  done
done
log "generation complete"

# ---- stages 2-5 (same commands as the Zatom sets) ----
stage manifest shifter --image=$IMG python scripts/eval_bandgap/mattergen_to_manifest.py $D
stage sun shifter --image=$IMG python scripts/eval_bandgap/sun_filter.py --manifest $D/manifest.csv \
  --reference data/matbench/processed/matbench_mp_gap_train_0_niggli.pt > $D/stage2.log 2>&1
mkdir -p $D/novelty_mp20
stage sun_mp20 shifter --image=$IMG python scripts/eval_bandgap/sun_filter.py --manifest $D/manifest.csv \
  --reference data/mp_20/processed/mp20.pt --out $D/novelty_mp20 > $D/novelty_mp20/stage2.log 2>&1
stage relax shifter --image=$IMG --module=gpu python scripts/eval_bandgap/mlff_relax.py \
  --manifest $D/manifest_survivors.csv > $D/stage3.log 2>&1
stage ehull shifter --image=$IMG python scripts/eval_bandgap/compute_ehull.py --manifest $D/manifest_relaxed.csv \
  --ppd $E/mp_hull/2023-02-07-ppd-mp.pkl.gz --sun-manifest $D/manifest_filtered.csv > $D/stage4.log 2>&1
cd /pscratch/sd/g/gautama/models
stage alignn /pscratch/sd/g/gautama/envs/alignn1/bin/python $REPO/scripts/eval_bandgap/predict_bandgap.py \
  --backend alignn --manifest $D/manifest_ehull.csv > $D/stage5_alignn.log 2>&1
mkdir -p $D/megnet
stage megnet env MEGNET_BANDGAP_MODEL=/pscratch/sd/g/gautama/models/MEGNet-MP-2019.4.1-BandGap-mfi \
  /pscratch/sd/g/gautama/envs/matgl1/bin/python $REPO/scripts/eval_bandgap/predict_bandgap.py \
  --manifest $D/manifest_ehull.csv --out $D/megnet > $D/stage5_megnet.log 2>&1
log "ALL_DONE $SET"
