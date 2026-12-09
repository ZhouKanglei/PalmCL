#!/usr/bin/env bash
# Base model, sequential fine-tuning, joint training, and all continual learning baselines for one seed.
# Usage: bash scripts/run_all.sh [seed]     (dataset at data/, results in runs/)
set -eo pipefail
SEED=${1:-0}
cd "$(dirname "$0")/.."
run() {  # run <name> <script> <args...>
  local name=$1; shift
  mkdir -p runs/$name
  python -u "$@" --seed $SEED --out runs/$name 2>&1 | tee runs/$name/log.txt
}
# base model (saved to checkpoints/base.pth on the first call), then sequential fine-tuning
run seqft_s$SEED benchmark/train.py --method finetune
# joint training upper bound
run joint_s$SEED benchmark/train.py --method joint --base_epochs 20
# continual learning baselines (er_star_hpe = STAR, pro_nc_hpe = ProNC, nc_hpe = NC-FSCIL)
for m in si_hpe ewc_hpe lwf_hpe derpp_hpe topic_hpe nc_hpe slca_hpe magr_hpe asal_hpe er_star_hpe pro_nc_hpe; do
  run ${m}_s$SEED benchmark/run_cl.py --model $m
done
python benchmark/summarize.py runs/*_s$SEED
