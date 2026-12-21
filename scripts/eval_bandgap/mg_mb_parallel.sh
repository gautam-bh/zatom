#!/bin/bash
# Finish a MatterGen chunked set on a dedicated 4-GPU node: generate the missing chunks in parallel
# (one worker per GPU), then run run_eval_resumable.sh, which skips every finished chunk and runs
# stages 2-5. Chunk names, sizes and seeds match run_eval_resumable.sh exactly, so the set is the
# same as if it had been generated sequentially. Resumable: rerun after preemption.
# Env: SET GUID NPT TARGET CHUNK MG_NUM_ATOMS_JSON NGPU (default 4); MG_CMD overrides the generator (tests).
set -u
W=/pscratch/sd/g/gautama/zatom_eval_wt; E=${E:-/pscratch/sd/g/gautama/zatom_eval}; D=$E/$SET
MGENV=/pscratch/sd/g/gautama/envs/mattergen; NGPU=${NGPU:-4}
export HF_HOME=/pscratch/sd/g/gautama/hf_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MG_CMD=${MG_CMD:-"env MG_NUM_ATOMS_JSON=$MG_NUM_ATOMS_JSON $MGENV/bin/python $W/scripts/eval_bandgap/mattergen_generate_sized.py"}
log() { echo "[$(date '+%F %T')] $*"; }
t=$TARGET; nchunks=$(( (NPT + CHUNK - 1) / CHUNK ))
digits=$(echo $t | tr -dc 0-9 | sed 's/^0*//'); digits=${digits:-0}
todo=(); for ((k = 0; k < nchunks; k++)); do
  [ -e $D/raw/t${t}_c$(printf %03d $k)/generated_crystals_cif.zip ] || todo+=($k); done
log "$SET: ${#todo[@]} of $nchunks chunks to generate: ${todo[*]:-none}"
worker() {  # worker <gpu> <chunk>...
  local gpu=$1; shift
  for k in "$@"; do
    local c=t${t}_c$(printf %03d $k); local out=$D/raw/$c
    local bs=$(( k == nchunks - 1 ? NPT - k * CHUNK : CHUNK ))
    local seed=$(( 1000 * k + ${#t} * 7 + digits ))
    rm -rf $out.tmp; mkdir -p $out.tmp
    echo "{\"target_bandgap\": $t, \"guidance\": $GUID, \"seed\": $seed, \"model\": \"dft_band_gap\", \"num_atoms_json\": \"$MG_NUM_ATOMS_JSON\"}" > $out.tmp/chunk_meta.json
    log "gpu $gpu: generate $c ($bs structures, seed $seed)"
    CUDA_VISIBLE_DEVICES=$gpu $MG_CMD $out.tmp --pretrained-name=dft_band_gap --batch_size=$bs --num_batches=1 \
      --properties_to_condition_on="{'dft_band_gap': $t}" --diffusion_guidance_factor=$GUID \
      --record_trajectories=False --seed=$seed > $out.tmp/generate.log 2>&1
    local rc=$?
    if [ $rc -ne 0 ] || [ ! -e $out.tmp/generated_crystals_cif.zip ]; then
      log "gpu $gpu: FAILED $c (exit $rc), see $out.tmp/generate.log"; return 1; fi
    mv $out.tmp $out; log "gpu $gpu: done $c"
  done
}
pids=(); for ((g = 0; g < NGPU; g++)); do
  mine=(); for ((i = g; i < ${#todo[@]}; i += NGPU)); do mine+=(${todo[$i]}); done
  [ ${#mine[@]} -gt 0 ] && { worker $g "${mine[@]}" & pids+=($!); }
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail = 0 ] || { log "generation failed"; exit 1; }
[ -n "${SKIP_STAGES:-}" ] && { log "SKIP_STAGES set, stopping after generation"; exit 0; }
REPO=$W GEN=mattergen CHUNK=$CHUNK MG_NUM_ATOMS_JSON=$MG_NUM_ATOMS_JSON \
  bash $W/scripts/eval_bandgap/run_eval_resumable.sh $SET $GUID $NPT $t
