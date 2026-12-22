#!/bin/bash
# Evaluate the multi-property checkpoint: six sets at MP20 sizes, spread over the node's GPUs
# (one worker per GPU, each running its sets through run_eval_resumable.sh: generation, novelty,
# CHGNet relaxation, E_hull, ALIGNN + MEGNet band gap, condition scoring). Resumable: rerun after
# preemption; every stage of every set skips what is already done.
#
#   set               conditions                                       guidance           n
#   mp_bg_cfg5        band gap 0.5/1/2/3/4 eV (compare fullft_mp20_cfg5)  shared 5          1000
#   mp_ehull_cfg2     e_above_hull = 0                                 shared 2           1000
#   mp_chemsys_cfg2   chemical_system = Li-Mn-O                        shared 2            500
#   mp_eform_cfg2     formation_energy_per_atom = -2.0 eV/atom          shared 2            500
#   mp_combo_pp       band gap 1/3 eV + e_above_hull 0 + requires O    per-property 5/2/2  500
#   mp_combo_shared   same conditions                                  shared 3            500
#   mp_combo_pp_hi    same conditions                                  per-property 7/4/4  500
#   mp_uncond         none (unconditional)                             0                  1000
#
# Guidance sweep: mp_{bg,ehull,chemsys,eform}_cfg<S> runs that set at shared guidance S
# (band gap 200 per target; the others 500, except the original mp_ehull_cfg2 at 1000).
#
# Env: ZATOM_CKPT (checkpoint to evaluate), NGPU (default 4), SETS (subset of the names above),
#      NPT_SCALE (divide every set size by this; tests), EXTRA_ARGS (extra generate args; tests),
#      SET_PREFIX (prefix for the output set dirs; tests, so they never mark the real sets done),
#      DRY_RUN=1 (print each set's run_eval_resumable.sh arguments as "DRY ..."; run nothing).
set -u
REPO=${REPO:-/global/u1/g/gautama/projects/zatom}; NGPU=${NGPU:-4}; NPT_SCALE=${NPT_SCALE:-1}
export GEN=zatom ZATOM_CKPT REPO
log() { echo "[$(date '+%F %T')] $*"; }
BASE="--experiment multiprop --num-nodes-file data/mp_20/num_nodes.pt ${EXTRA_ARGS:-}"
COMBO="--cond e_above_hull=0 --cond required_elements=O"

run_set() {  # run_set <gpu> <set>
  local gpu=$1 set=$2 guid targets npt args
  case $set in
    mp_ehull_cfg2)   guid=2; npt=1000; targets=nan; args="--cond e_above_hull=0" ;;
    mp_combo_pp)     guid=1; npt=250;  targets="1.0 3.0"
                     args="$COMBO --guidance band_gap=5 --guidance e_above_hull=2 --guidance required_elements=2" ;;
    mp_combo_pp_hi)  guid=1; npt=250;  targets="1.0 3.0"
                     args="$COMBO --guidance band_gap=7 --guidance e_above_hull=4 --guidance required_elements=4" ;;
    mp_combo_shared) guid=3; npt=250;  targets="1.0 3.0"; args="$COMBO" ;;
    mp_uncond)       guid=0; npt=1000; targets=nan; args="" ;;
    mp_bg_cfg[0-9]*)      guid=${set#mp_bg_cfg};      npt=200; targets="0.5 1.0 2.0 3.0 4.0"; args="" ;;
    mp_ehull_cfg[0-9]*)   guid=${set#mp_ehull_cfg};   npt=500; targets=nan; args="--cond e_above_hull=0" ;;
    mp_chemsys_cfg[0-9]*) guid=${set#mp_chemsys_cfg}; npt=500; targets=nan; args="--cond chemical_system=Li-Mn-O" ;;
    mp_eform_cfg[0-9]*)   guid=${set#mp_eform_cfg};   npt=500; targets=nan; args="--cond formation_energy_per_atom=-2.0" ;;
    *) log "unknown set $set"; return 1 ;;
  esac
  npt=$(( npt / NPT_SCALE )); [ $npt -lt 1 ] && npt=1
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY ${SET_PREFIX:-}$set $guid $npt $targets | $BASE $args"; return 0; fi
  log "gpu $gpu: $set start"
  CUDA_VISIBLE_DEVICES=$gpu ZATOM_ARGS="$BASE $args" \
    bash $REPO/scripts/eval_bandgap/run_eval_resumable.sh ${SET_PREFIX:-}$set $guid $npt $targets \
    > /pscratch/sd/g/gautama/zatom_eval/logs/${SET_PREFIX:-}$set.log 2>&1
  local rc=$?; log "gpu $gpu: $set exit $rc"; return $rc
}

# Balanced by cost: per-property guidance runs 4 copies per structure, shared runs 2
ASSIGN=("mp_bg_cfg5" "mp_ehull_cfg2" "mp_chemsys_cfg2 mp_eform_cfg2" "mp_combo_pp mp_combo_shared")
if [ -n "${SETS:-}" ]; then ASSIGN=(); i=0; for s in $SETS; do ASSIGN[$((i % NGPU))]+="$s "; i=$((i + 1)); done; fi
mkdir -p /pscratch/sd/g/gautama/zatom_eval/logs
pids=(); for ((g = 0; g < NGPU && g < ${#ASSIGN[@]}; g++)); do
  ( fail=0; for s in ${ASSIGN[$g]}; do run_set $g $s || fail=1; done; exit $fail ) & pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
log "all sets finished, fail=$fail"
exit $fail
