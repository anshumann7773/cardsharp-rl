#!/bin/bash
# Second round: reinforcement learning that keeps exploring. The bonus is chosen on the dev hands, never on the test.
# explore.py writes the <move> tag for the model, so the checks have to do the same (--tag).
set -u
mkdir -p logs results runs
rm -f logs/done_more
step() { local name=$1; shift
  [ -f "logs/$name.ok" ] && return
  echo "$(date +%T) $name"
  if "$@" > "logs/$name.log" 2>&1; then touch "logs/$name.ok"; else echo "$(date +%T) FAILED $name"; tail -5 "logs/$name.log"; fi; }

step prepare_more python prepare.py
for b in 0.05 0.1 0.2; do
  step "probe_$b" python explore.py --steps 150 --bonus $b --out "runs/probe_$b"
  step "eval_probe_$b" python evaluate.py --name "probe_$b" --data data/dev.jsonl --batch 128 --tag --adapter "runs/probe_$b"
done
best=$(python -c "
import json, pathlib
got = {b: json.loads(p.read_text())['accuracy'] for b in ('0.05', '0.1', '0.2')
       if (p := pathlib.Path(f'results/probe_{b}.json')).exists()}
print(max(got, key=got.get))") || { echo "no probe worked"; exit 1; }
echo "bonus $best"
step explore python explore.py --bonus "$best" --out runs/explore
step eval_explore python evaluate.py --name explore --batch 128 --tag --adapter runs/explore
step explore_after python explore.py --bonus "$best" --start runs/sft_all --out runs/explore_after
step eval_explore_after python evaluate.py --name explore_after --batch 128 --tag --adapter runs/explore_after
echo "$(date +%T) all done"
touch logs/done_more
