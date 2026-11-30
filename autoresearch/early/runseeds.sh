#!/bin/bash
# Fixed runner (part of the harness; the agent must not edit it).
# Runs early_train.py with seeds 0..4 and prints the per-seed scores and the mean.
# Usage: ./runseeds.sh > run.log 2>&1 ; tail -n 25 run.log
cd "$(dirname "$0")"
PY=${PY:-/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python}
scores=()
for s in 0 1 2 3 4; do
  EARLY_SEED=$s timeout 420 "$PY" early_train.py > "run_seed$s.log" 2>&1
  sc=$(grep "^score:" "run_seed$s.log" | awk '{print $2}')
  if [ -z "$sc" ]; then
    echo "seed $s: CRASH"; grep "^BUDGET_KILL" "run_seed$s.log"; tail -n 20 "run_seed$s.log"
    echo "mean_score: 0.000000"; exit 1
  fi
  scores+=("$sc")
done
grep -E "^(w[0-3]|w0_attrs|ref_|aa_|dept_|wall_seconds|peak_rss_gb)" run_seed0.log
for i in 0 1 2 3 4; do echo "seed$i: ${scores[$i]}"; done
python3 -c "import sys; v=[float(x) for x in sys.argv[1:]]; print(f'mean_score: {sum(v)/len(v):.6f}')" "${scores[@]}"
