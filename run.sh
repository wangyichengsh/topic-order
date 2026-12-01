#!/usr/bin/env bash
# Grid: data order x seed (QB balancing). Finished runs are skipped, so re-run after an interruption.
#   bash run.sh
#   ORDERS="shuffle blocked20 blocked5 blocked1" SEEDS="1 2 3" bash run.sh
#   ORDERS="mix2 mix4 mix8 mix16" bash run.sh                          # topics per step
#   TAG=qb_b098 EXTRA="--beta1 0.98" ORDERS="shuffle blocked1" bash run.sh  # Adam momentum
#   TAG=dense EXTRA="--dense" ORDERS="shuffle blocked1" bash run.sh      # dense control
#   TAG=qbw16 EXTRA="--qb-window 16" ORDERS="shuffle blocked1" bash run.sh
set -euo pipefail

DATA=${DATA:-data/streams}
OUT=${OUT:-runs}
ORDERS=${ORDERS:-"shuffle blocked20"}
BALANCE=${BALANCE:-qb}
SEEDS=${SEEDS:-"1 2"}
EXTRA=${EXTRA:-}
TAG=${TAG:-$BALANCE}  # run directory suffix

for seed in $SEEDS; do
  for o in $ORDERS; do
    dir="$OUT/${o}_${TAG}_s${seed}"
    if [[ -f "$dir/done" ]]; then echo "skip $dir"; continue; fi
    case $o in
      shuffle) args="--order shuffle" ;;
      blocked*) args="--order blocked --segment-steps ${o#blocked}" ;;
      mix*) args="--order mix --mix-topics ${o#mix}" ;;
      *) echo "unknown order $o"; exit 1 ;;
    esac
    echo "=== $o $BALANCE seed $seed -> $dir"
    mkdir -p "$dir"
    PYTORCH_ALLOC_CONF="expandable_segments:True" \
      python train.py --data "$DATA" --out "$dir" $args --balance "$BALANCE" --seed "$seed" $EXTRA \
      2>&1 | tee "$dir/train.log"
  done
done
python analyze.py "$OUT"
