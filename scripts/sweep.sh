#!/usr/bin/env bash
# Pre-registered sweep (docs/PROTOCOL.md). Two tiers, same code:
#   TIER=lite (default)  fits an 8 GB laptop: data "lite" (50 Panda layouts), d=256/4 layers, 3000 steps
#   TIER=full            the pre-registered protocol: data v2, d=384/6 layers, 8000 steps, 8 seeds (a GPU box)
#
#   scripts/sweep.sh [stage ...]    stages: data core extras language dose layouts cells
#
# Each seed now gets its own label scrambling; the published v1/lite runs all used SHUFFLE_SEED=12345.
# Every stage is resumable (finished runs and evaluations are skipped) and ordered so that stopping at any
# point leaves complete seed blocks: all conditions of seed 17, then seed 29, and so on. The analysis reports
# exactly the seeds that finished. One training at a time.
set -uo pipefail
cd "$(dirname "$0")/.."; [ -f .venv/bin/activate ] && source .venv/bin/activate
export XEMB_RES=384
TIER=${TIER:-lite}
if [ "$TIER" = full ]; then
  DATA=${DATA:-v2}; STEPS=${STEPS:-8000}; ARCH=${ARCH:-"--d 384 --layers 6"}; NL=${NL:-100}
  SEEDS=${SEEDS:-"17 29 43 61 73 89 101 113"}; DOSE="25 50"
else
  DATA=${DATA:-lite}; STEPS=${STEPS:-3000}; ARCH=${ARCH:-"--d 256 --layers 4"}; NL=${NL:-50}
  SEEDS=${SEEDS:-"17 29 43 61 73"}; DOSE="12 25"
fi
HO=${HO:-red,right}
[ "$TIER" = full ] && HOONLY="" || HOONLY="--heldout_only"   # lite: held-out instruction only (4x faster)
ROOT=$([ "$DATA" = v1 ] && echo runs || echo "runs_$DATA")
INFIX=$([ "$DATA" = v1 ] && echo "" || echo "${DATA}_")
SUF=$([ "$DATA" = v1 ] && echo "" || echo "_$DATA")
STAGES=${@:-data core extras language dose}
mkdir -p logs

run() {  # name seed [extra train args...]   (name = run folder: condition plus suffixes)
  local name=$1 seed=$2; shift 2
  local cond=${name%%_p[0-9]*}; cond=${cond%%_s[0-9]*lay}; cond=${cond%_idtext}; cond=${cond%_para}; cond=${cond%_flow}
  local d="$ROOT/${HO/,/-}/b0/$name/s$seed"
  [ -f "$d/train_log.json" ] || python -W ignore scripts/train.py --data "$DATA" --condition "$cond" --seed "$seed" --heldout "$HO" --steps "$STEPS" --shuffle_seed "${SHUFFLE_SEED:-$seed}" $ARCH "$@" >> logs/train_$DATA.log 2>&1
  local tag="test_Sawyer_${INFIX}${HO/,/-}_b0_${name}_s${seed}"
  [ -f "$d/train_log.json" ] || { echo "$(date +%T) FAILED train $name s$seed" >> logs/progress_$DATA.log; return; }
  [ -f "results/rollouts/$tag.jsonl" ] || python -W ignore scripts/evaluate.py --run "$d" --n_layouts "$NL" --group 12 $HOONLY 2>&1 | tail -1 >> logs/eval_$DATA.log
  echo "$(date +%T) done $name s$seed" >> logs/progress_$DATA.log
}

for st in $STAGES; do
  case $st in
    data)     python scripts/collect.py --version "$DATA" --skip_test_demos && python scripts/cache_features.py --manifest "data/manifests/train_episodes${SUF}.json" && python scripts/cache_text.py ;;
    core)     for s in $SEEDS; do for c in joint_correct joint_shuffled joint_swap_dest sawyer_only; do run $c $s; done; done ;;
    extras)   for s in $SEEDS; do for c in joint_blank sawyer_only_matched vision_only joint_swap_color; do run $c $s; done; done ;;
    language) for s in 17 29 43; do
                run joint_correct_idtext $s --text_mode id
                run joint_correct_para $s --paraphrase
                python -W ignore scripts/evaluate.py --run $ROOT/${HO/,/-}/b0/joint_correct_para/s$s --n_layouts $NL --group 5 --phrasing test --tag_suffix _wordtest >> logs/eval_$DATA.log 2>&1
                python -W ignore scripts/evaluate.py --run $ROOT/${HO/,/-}/b0/joint_correct_idtext/s$s --n_layouts $NL --group 5 --tag_suffix _canon >> logs/eval_$DATA.log 2>&1
              done ;;
    dose)     for s in 17 29 43; do for n in $DOSE; do run joint_correct_p$n $s --n_panda_layouts $n; done; done ;;
    layouts)  for s in 17 29 43; do for n in 40 80; do run sawyer_only_s${n}lay $s --n_sawyer_layouts $n; done; done ;;   # needs DATA=v2
    cells)    for h in red,left blue,left blue,right; do for s in 17 29 43; do for c in sawyer_only joint_correct joint_shuffled; do HO=$h run $c $s; done; done; done ;;
  esac
done
python scripts/validate_artifacts.py --write-manifest
python scripts/analyze.py --data "$DATA" --out "results/ANALYSIS_$DATA.md"
