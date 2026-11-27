# Early-winner agenda (v2): larger bets, 7-window metric

Score = mean department-level units_captured over W=1..3, averaged over the 7 rolling windows (eval_v2.py full).
Baseline a92fe56: **0.592320** (screen 0.572592). Merge rule: full score +0.004 and no fall in more than 2 of 7 windows.

## E1. Analog forecasting (branch bet/E1): not merged
- The 20 nearest finished launches in the same department, on the early curve, price and product type: 0.5901
  (-0.0022, worse in 4/7). Helped Apr-Aug 2020, hurt Feb-Apr 2020.
- v2, with outcomes relative to the department mean and k=50: 0.5833 (-0.009).
- Lesson: analogs in the same feature space the trees already use add noise, not information. kNN only pays if the
  neighbour space carries something new, so E2 tries a text space instead.
