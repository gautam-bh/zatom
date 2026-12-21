#!/bin/bash -l
# Evaluate the multi-property run's best checkpoint (scripts/eval_bandgap/multiprop_eval_sets.sh).
# Submit with --dependency=afterok:<training job> so it starts when training finishes; the best
# checkpoint (lowest val_matbench/loss, as recorded by ModelCheckpoint in last.ckpt) is resolved at
# start and copied to $SCRATCH/zatom_eval/ckpts/multiprop_best.ckpt so requeues use the same file.
#   sbatch --dependency=afterok:<job> scripts/perlmutter/regular/eval_multiprop.sh <run checkpoint dir>
#SBATCH -C gpu&hbm80g
#SBATCH --qos=overrun
#SBATCH --account=m5008_g
#SBATCH --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1
#SBATCH --module=gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --time=08:00:00
#SBATCH --time-min=01:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH --job-name=eval-multiprop
#SBATCH --output=/pscratch/sd/g/gautama/zatom_eval/logs/eval_multiprop_%j.out
#SBATCH --error=/pscratch/sd/g/gautama/zatom_eval/logs/eval_multiprop_%j.out
REPO=/global/u1/g/gautama/projects/zatom; cd $REPO || exit 1
CKPT_DIR=${1:?Usage: sbatch $0 <run checkpoint dir>}
source $REPO/scripts/perlmutter/regular/lora_bandgap_requeue.sh
echo "start $(date) on $(hostname), restart count ${SLURM_RESTART_COUNT:-0}, commit $(git rev-parse --short HEAD)"
BEST=/pscratch/sd/g/gautama/zatom_eval/ckpts/multiprop_best.ckpt
if [ ! -e $BEST ]; then
  SRC=$(shifter --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1 python -c "
import torch, sys
ck = torch.load('$CKPT_DIR/last.ckpt', map_location='cpu', weights_only=False, mmap=True)
for key, state in ck.get('callbacks', {}).items():
    if 'ModelCheckpoint' in key and state.get('monitor') == 'val_matbench/loss' and state.get('best_model_path'):
        print(state['best_model_path'], state.get('best_model_score'), file=sys.stderr); print(state['best_model_path']); break
" < /dev/null)
  [ -n "$SRC" ] && [ -e "$SRC" ] || { echo "ERROR: no best checkpoint found via $CKPT_DIR/last.ckpt"; exit 1; }
  echo "best checkpoint: $SRC"
  cp -p "$SRC" $BEST.tmp && mv $BEST.tmp $BEST && echo "$SRC" > $BEST.source
fi
echo "evaluating $(cat $BEST.source)"
export ZATOM_CKPT=$BEST
run_with_timeout_requeue bash $REPO/scripts/eval_bandgap/multiprop_eval_sets.sh
echo "finished $(date), exit status $TRAIN_STATUS"
exit $TRAIN_STATUS
