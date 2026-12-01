#!/usr/bin/env bash
# The two controls for "why are single-topic batches worse", each next to shuffle.
#   dense   no router at all (same active size): does the gap need an MoE?
#   qbw16   QB bias averaged over the last 16 steps (= one step of each topic in
#           blocked1): balance over the topic mix instead of within each one-topic step.
set -euo pipefail
TAG=dense EXTRA="--dense ${EXTRA:-}" ORDERS="shuffle blocked1" bash run.sh
TAG=qbw16 EXTRA="--qb-window 16 ${EXTRA:-}" ORDERS="shuffle blocked1" bash run.sh
