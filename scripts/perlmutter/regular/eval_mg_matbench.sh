#!/bin/bash -l
# Finish MatterGen's matbench-size 4 eV set (mg_mb_cfg2) on a dedicated GPU node. The shared login GPU
# kept OOMing on these large cells (other users held 20-30 GB). Same overrun/requeue structure as
# finetune_ddp_tft_fullft_bandgap.sh; the work itself (mg_mb_parallel.sh) is resumable chunk by chunk.
#SBATCH -C gpu
#SBATCH --qos=overrun
#SBATCH --account=m5008_g
#SBATCH --image=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1
#SBATCH --module=gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --time=06:00:00
#SBATCH --time-min=01:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH --job-name=eval-mg-matbench
#SBATCH --output=/pscratch/sd/g/gautama/zatom_eval/logs/eval_mg_matbench_%j.out
#SBATCH --error=/pscratch/sd/g/gautama/zatom_eval/logs/eval_mg_matbench_%j.out
W=/pscratch/sd/g/gautama/zatom_eval_wt; cd $W || exit 1
source /global/u1/g/gautama/projects/zatom/scripts/perlmutter/regular/lora_bandgap_requeue.sh
echo "start $(date) on $(hostname), restart count ${SLURM_RESTART_COUNT:-0}, commit $(git rev-parse --short HEAD)"
export SET=mg_mb_cfg2 GUID=2.0 NPT=200 TARGET=4.0 CHUNK=25 MG_NUM_ATOMS_JSON=$W/scripts/eval_bandgap/matbench_num_atoms.json
run_with_timeout_requeue bash $W/scripts/eval_bandgap/mg_mb_parallel.sh
echo "finished $(date), exit status $TRAIN_STATUS"
exit $TRAIN_STATUS
