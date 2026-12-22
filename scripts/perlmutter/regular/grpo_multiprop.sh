#!/bin/bash -l
#SBATCH -C gpu&hbm80g
#SBATCH --qos=overrun
#SBATCH --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1
#SBATCH --module=gpu,nccl-plugin
#SBATCH --account=m5008_g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --time=18:00:00
#SBATCH --time-min=01:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH --job-name=grpo-multiprop
#SBATCH --output=/pscratch/sd/g/gautama/zatom_rl/logs/grpo_%j.out
#SBATCH --error=/pscratch/sd/g/gautama/zatom_rl/logs/grpo_%j.out
# GRPO stability fine-tuning of the multi-property model (docs/superpowers/specs/
# 2026-12-22-grpo-stability-design.md). Overrun pattern: >= 1 h pieces, requeue on preemption
# or time limit; training resumes from <out_dir>/rl_state.pt and stops after max_train_hours
# of training (accumulated across pieces).
#   sbatch scripts/perlmutter/regular/grpo_multiprop.sh <multiprop.ckpt> <out_dir> [train_grpo args...]
# Submit from the repo checkout to run (the worktree); SLURM_SUBMIT_DIR is the repo.
set -u
REPO=${SLURM_SUBMIT_DIR:?submit from the repo checkout}
cd "$REPO" || exit 1
CKPT=${1:?Usage: sbatch $0 <multiprop.ckpt> <out_dir> [train args]}
OUT=${2:?Usage: sbatch $0 <multiprop.ckpt> <out_dir> [train args]}
shift 2
EXTRA=("$@")
RELAX_STEPS=${RELAX_STEPS:-150}

# Pre-deploy gate (as every launcher): the suite must have passed on this exact commit
if [ "${SKIP_PREDEPLOY:-0}" != "1" ] && [ "$(cat .predeploy_ok 2>/dev/null)" != "$(git rev-parse HEAD)" ]; then
    echo "ERROR: the pre-deploy suite has not passed on commit $(git rev-parse --short HEAD)."
    echo "       Run 'bash scripts/perlmutter/predeploy.sh' on a login node, then resubmit."
    exit 1
fi
source scripts/perlmutter/regular/lora_bandgap_requeue.sh
mkdir -p "$OUT" /pscratch/sd/g/gautama/zatom_rl/logs
echo "start $(date) on $(hostname), restart ${SLURM_RESTART_COUNT:-0}, commit $(git rev-parse --short HEAD)"
if [ -e "$OUT/grpo_final.ckpt" ]; then echo "already finished: $OUT/grpo_final.ckpt"; exit 0; fi
MAX_FAILURES=${MAX_FAILURES:-3}

export_and_copy() {
    shifter --env=PYTHONPATH=$REPO python scripts/rl/export_checkpoint.py "$OUT/rl_state.pt" \
        --base "$CKPT" --out "$OUT/grpo_final.ckpt" || { echo "ERROR: export failed"; return 1; }
    CFS=/global/cfs/cdirs/m5008/$USER/zatom_checkpoints/grpo/$(basename "$OUT")
    mkdir -p "$CFS" && cp -p "$OUT/grpo_final.ckpt" "$OUT/rl_state.pt" "$OUT/metrics.jsonl" "$CFS"/ \
        && echo "copied to $CFS" || echo "WARNING: CFS copy failed; results only on pscratch ($OUT)"
}
# Training finished in an earlier piece but the export did not complete
if [ -e "$OUT/DONE" ]; then export_and_copy; exit $?; fi

# Reward workers, one set per GPU, on the host (ALIGNN/MEGNet are host venvs)
WROOT=$OUT/workers
stop_workers() { for d in "$WROOT"/rank*/*/; do touch "$d/stop"; done; }
pids=()
for g in 0 1 2 3; do
    bash scripts/rl/start_workers.sh "$WROOT/rank$g" $g $RELAX_STEPS & pids+=($!)
done
for p in "${pids[@]}"; do wait $p || { echo "ERROR: reward workers failed to start"; stop_workers; exit 1; }; done

export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_ADDR=$(hostname) MASTER_PORT=$((29000 + SLURM_JOB_ID % 1000))
# Like run_with_timeout_requeue, but remembers whether the time-limit requeue fired
REQUEUED=0
trap 'echo "Time limit near: requeueing SLURM job $SLURM_JOB_ID"; REQUEUED=1; scontrol requeue "$SLURM_JOB_ID"' USR1
bash -c "
    srun --kill-on-bad-exit=1 shifter --env=PYTHONPATH=$REPO python scripts/rl/train_grpo.py \
        --ckpt $CKPT --out-dir $OUT --worker-root $WROOT ${EXTRA[*]:-}
" &
TRAIN_PID=$!
while true; do
    wait $TRAIN_PID; TRAIN_STATUS=$?
    [ -e /proc/$TRAIN_PID ] || break
done
trap - USR1
echo "training exit status $TRAIN_STATUS (requeued by time limit: $REQUEUED)"

stop_workers
if [ -e "$OUT/DONE" ]; then export_and_copy; exit $?; fi
if [ "$TRAIN_STATUS" != 0 ] && [ "$REQUEUED" = 0 ]; then
    # Transient failures (a worker or NCCL error) resume from rl_state.pt; cap the retries
    n=$(( $(cat "$OUT/failures" 2>/dev/null || echo 0) + 1 )); echo $n > "$OUT/failures"
    if [ $n -le $MAX_FAILURES ]; then
        echo "training failed (failure $n of $MAX_FAILURES allowed): requeueing"
        scontrol requeue "$SLURM_JOB_ID"; exit 0
    fi
    echo "ERROR: training failed $n times; giving up (see $OUT)"
fi
exit $TRAIN_STATUS
