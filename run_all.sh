#!/bin/bash
# Every run in the README, in order. A run that fails is noted and the rest goes on.
set -u
mkdir -p logs results runs
step() { local name=$1; shift
  [ -f "logs/$name.ok" ] && return
  echo "$(date +%T) $name"
  if "$@" > "logs/$name.log" 2>&1; then touch "logs/$name.ok"; else echo "$(date +%T) FAILED $name"; tail -5 "logs/$name.log"; fi; }
test_it() { step "eval_$1" python evaluate.py --name "$1" --batch 128 "${@:2}"; }

step prepare python prepare.py
step tests python -m pytest -q
test_it before
test_it before_think --think
step sft_4800 python train.py sft --hands 32 --steps 150 --out runs/sft_4800
test_it sft_4800 --adapter runs/sft_4800
step rl python train.py rl --steps 600 --out runs/rl
test_it rl --adapter runs/rl
step rl_think python train.py rl --think --steps 600 --out runs/rl_think
test_it rl_think --think --adapter runs/rl_think
step sft_all python train.py sft --hands 32 --steps 1166 --out runs/sft_all
test_it sft_all --adapter runs/sft_all
echo "$(date +%T) all done"
touch logs/done
