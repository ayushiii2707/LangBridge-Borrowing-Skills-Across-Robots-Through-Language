#!/usr/bin/env bash
# Ensembled evaluation of the existing checkpoints on the frozen test layouts. Resumable: finished models are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate; export XEMB_RES=384
mkdir -p logs
run() {  # run-folder tag
  [ -f "results/aux_rollouts/$2_ens.jsonl" ] && return
  python -W ignore scripts/evaluate.py --run "$1" --n_layouts 50 --group 12 --heldout_only --ensemble > logs/ensemble_last.log 2>&1 \
    && echo "$(date +%T) done $2 | $(grep heldout logs/ensemble_last.log | tail -1)" >> logs/progress_ensemble.log \
    || echo "$(date +%T) FAILED $2" >> logs/progress_ensemble.log
}
for s in 17 29 43 61 73; do for c in joint_correct joint_shuffled joint_swap_dest sawyer_only; do
  run runs_lite/red-right/b0/$c/s$s test_Sawyer_lite_red-right_b0_${c}_s$s
done; done
for c in joint_correct sawyer_only; do run runs/red-right/b0/$c/s17 test_Sawyer_red-right_b0_${c}_s17; done
python scripts/compare_ensemble.py
