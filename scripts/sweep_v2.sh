#!/usr/bin/env bash
# Pre-registered v2 sweep (docs/PROTOCOL.md). Every stage is resumable: finished runs and evaluations are skipped.
#   scripts/sweep_v2.sh [stage ...]        stages: data primary controls dose layouts language cells
# One training at a time (8 GB machine). Expect roughly 75 minutes per training run on an Apple M2.
set -uo pipefail
cd "$(dirname "$0")/.."; [ -f .venv/bin/activate ] && source .venv/bin/activate
export XEMB_RES=384
STEPS=${STEPS:-8000}; ARCH="--d 384 --layers 6"; HO=${HO:-red,right}
SEEDS=${SEEDS:-"17 29 43 61 73 89 101 113"}
STAGES=${@:-data primary controls dose layouts language cells}
mkdir -p logs

run() {  # name seed [extra train args...]   (name is the run folder: condition plus suffixes)
  local name=$1 seed=$2; shift 2
  local cond=${name%%_p[0-9]*}; cond=${cond%%_s[0-9]*lay}; cond=${cond%_idtext}; cond=${cond%_para}
  local d="runs_v2/${HO/,/-}/b0/$name/s$seed"
  [ -f "$d/train_log.json" ] || python -W ignore scripts/train.py --data v2 --condition "$cond" --seed "$seed" --heldout "$HO" --steps "$STEPS" $ARCH "$@" >> logs/train_v2.log 2>&1
  local tag="test_Sawyer_v2_${HO/,/-}_b0_${name}_s${seed}"
  [ -f "results/rollouts/$tag.jsonl" ] || python -W ignore scripts/evaluate.py --run "$d" --n_layouts 100 --group 5 2>&1 | tail -1 >> logs/eval_v2.log
  echo "$(date +%T) done $name s$seed" >> logs/progress_v2.log
}

for st in $STAGES; do
  case $st in
    data)      python scripts/collect.py --version v2 && python scripts/cache_features.py --manifest data/manifests/train_episodes_v2.json && python scripts/cache_text.py ;;
    primary)   for s in $SEEDS; do for c in sawyer_only joint_correct joint_shuffled joint_swap_dest joint_swap_color joint_blank; do run $c $s; done; done ;;
    controls)  for s in $SEEDS; do for c in vision_only sawyer_only_matched; do run $c $s; done; done ;;
    dose)      for s in 17 29 43; do for n in 25 50; do run joint_correct_p$n $s --n_panda_layouts $n; done; done ;;
    layouts)   for s in 17 29 43; do for n in 40 80; do run sawyer_only_s${n}lay $s --n_sawyer_layouts $n; done; done ;;
    language)  for s in 17 29 43; do
                 run joint_correct_idtext $s --text_mode id
                 run joint_correct_para $s --paraphrase
                 python -W ignore scripts/evaluate.py --run runs_v2/${HO/,/-}/b0/joint_correct_para/s$s --n_layouts 100 --group 5 --phrasing test --tag_suffix _wordtest >> logs/eval_v2.log 2>&1
               done ;;
    cells)     for h in red,left blue,left blue,right; do for s in 17 29 43; do for c in sawyer_only joint_correct joint_shuffled; do HO=$h run $c $s; done; done; done ;;
  esac
done
python scripts/analyze.py --data v2 --out results/ANALYSIS_v2.md
