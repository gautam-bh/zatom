#!/bin/bash -l
#SBATCH -C gpu&hbm80g
#SBATCH --qos=overrun
#SBATCH --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1
#SBATCH --module=gpu,nccl-plugin
#SBATCH --account=m5008_g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --time=12:00:00
#SBATCH --time-min=01:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH --job-name=eval-grpo
#SBATCH --output=/pscratch/sd/g/gautama/zatom_rl/logs/eval_grpo_%j.out
#SBATCH --error=/pscratch/sd/g/gautama/zatom_rl/logs/eval_grpo_%j.out
# Evaluate the exported GRPO checkpoint on the multiprop sets (prefixed, so the base model's
# results stay untouched) plus an unconditional set, and the base model's unconditional set
# for comparison (skipped stage by stage if already done). Resumable across requeues.
#   sbatch --dependency=afterok:<grpo job> scripts/perlmutter/regular/eval_grpo.sh <grpo.ckpt> [prefix] [base.ckpt]
# DRY_RUN=1 prints the set calls and runs nothing (tests).
set -u
REPO=${SLURM_SUBMIT_DIR:?submit from the repo checkout}
cd "$REPO" || exit 1
CKPT=${1:?Usage: sbatch $0 <grpo.ckpt> [prefix] [base.ckpt]}
PREFIX=${2:-grpo_}
BASE_CKPT=${3:-/pscratch/sd/g/gautama/zatom_eval/ckpts/multiprop_best.ckpt}
SETS_RL=${SETS_RL:-"mp_bg_cfg5 mp_ehull_cfg2 mp_chemsys_cfg2 mp_eform_cfg2 mp_combo_pp mp_combo_shared mp_uncond mp_bg_cfg4"}
[ -e "$CKPT" ] || { echo "ERROR: no checkpoint $CKPT"; exit 1; }
source scripts/perlmutter/regular/lora_bandgap_requeue.sh
echo "start $(date) on $(hostname), restart ${SLURM_RESTART_COUNT:-0}, commit $(git rev-parse --short HEAD)"
export REPO
run_both() {
  echo "ckpt=$CKPT"
  ZATOM_CKPT=$CKPT SET_PREFIX=$PREFIX SETS="$SETS_RL" bash scripts/eval_bandgap/multiprop_eval_sets.sh || return 1
  echo "ckpt=$BASE_CKPT"
  ZATOM_CKPT=$BASE_CKPT SET_PREFIX= SETS="mp_uncond" bash scripts/eval_bandgap/multiprop_eval_sets.sh
}
if [ "${DRY_RUN:-0}" = 1 ]; then run_both; exit $?; fi
export -f run_both; export CKPT PREFIX BASE_CKPT SETS_RL
run_with_timeout_requeue bash -c run_both
echo "finished $(date), exit status $TRAIN_STATUS"
exit $TRAIN_STATUS
