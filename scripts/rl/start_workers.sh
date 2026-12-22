#!/bin/bash
# Start the three GRPO reward workers for one GPU, on the host (ALIGNN/MEGNet environments are
# host Python venvs the training container cannot run). Protocol: zatom/rl/scoring.py.
#   bash scripts/rl/start_workers.sh <workdir> <gpu> [max_relax_steps]
# Writes <workdir>/<backend>/{pid,worker.log}. Stop with: touch <workdir>/*/stop
set -u
W=$1; GPU=$2; STEPS=${3:-150}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
IMG=registry.nersc.gov/dasrepo/acmwhb/zatom:0.0.1
mkdir -p $W/structure $W/alignn $W/megnet
rm -f $W/*/stop $W/*/req_*.json $W/*/resp_*.json
CUDA_VISIBLE_DEVICES=$GPU nohup shifter --image=$IMG --module=gpu --env=PYTHONPATH=$REPO \
  python $REPO/scripts/rl/score_worker.py --backend structure --dir $W/structure --max-steps $STEPS \
  > $W/structure/worker.log 2>&1 < /dev/null &
echo $! > $W/structure/pid
CUDA_VISIBLE_DEVICES=$GPU nohup /pscratch/sd/g/gautama/envs/alignn1/bin/python \
  $REPO/scripts/rl/score_worker.py --backend alignn --dir $W/alignn > $W/alignn/worker.log 2>&1 < /dev/null &
echo $! > $W/alignn/pid
CUDA_VISIBLE_DEVICES=$GPU nohup /pscratch/sd/g/gautama/envs/matgl1/bin/python \
  $REPO/scripts/rl/score_worker.py --backend megnet --dir $W/megnet > $W/megnet/worker.log 2>&1 < /dev/null &
echo $! > $W/megnet/pid
# Wait until every worker has loaded its models (prints "ready"), or one died. /proc, not
# `kill -0`: shifter's setuid launch makes kill -0 fail with EPERM on a live process.
for b in structure alignn megnet; do
  for i in $(seq 1 600); do
    grep -q "worker ready" $W/$b/worker.log 2>/dev/null && break
    [ -e /proc/$(cat $W/$b/pid) ] || { echo "ERROR: $b worker died, see $W/$b/worker.log"; exit 1; }
    sleep 1
  done
  grep -q "worker ready" $W/$b/worker.log || { echo "ERROR: $b worker not ready after 600 s"; exit 1; }
done
echo "workers ready in $W (gpu $GPU)"
