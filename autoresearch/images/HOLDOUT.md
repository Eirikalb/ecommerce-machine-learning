# HOLDOUT: the photo features on the untouched August 2020 holdout (E30–E32)

The holdout is H&M launches of 2020-08-01..08-18, scored on units sold on days 7–34. It covers departments with 10+
launches: 1,195 articles in 72 departments. The models train on every launch whose 35-day outcome had ended by
Aug 1. This is the setup the early-winner loop used for E27, E122 and E126. Each variant was scored once per seed,
4 seeds, with nothing tuned on it. Code `holdout.py`, output `holdout_e30.txt`, log `results_holdout.tsv`.

## What held up and what didn't

| This loop's model | Score, days 1–3 (seed mean) | Before launch |
|---|---|---|
| Current model (a30e8be: ViT-L/14 ridge + PCA + photo/text network) | 0.610 | 0.538 |
| Without the network (photos as ridge + PCA only) | 0.614 | 0.511 |
| No photo features at all | 0.605 | 0.495 |
| Brand-robust setting (E22: no old-stock photos in the probes, no PCA) | 0.614 | 0.540 |

| Paired difference (seed means) | Days 1–3 [95% CI over departments] | Seeds ahead | Before launch [95% CI] |
|---|---|---|---|
| Network vs no network | −0.004 [−0.029, +0.024] | 2/4 | +0.026 [−0.030, +0.101] |
| Photos without the network vs no photos | +0.010 [−0.024, +0.049] | 3/4 | +0.017 [−0.042, +0.085] |
| All photo features vs none | +0.006 [−0.042, +0.059] | 3/4 | +0.043 [−0.036, +0.157] |
| Brand-robust vs current | +0.004 [−0.012, +0.018] | 4/4 | +0.002 [−0.019, +0.023] |

- **Nothing fails, nothing is proven.** Every difference points the way the 7 windows predicted, except the
  network's day 1–3 gain: −0.004 here against +0.006 to +0.011 on the windows (E10n, four seeds). Every interval
  includes zero. With 1,195 articles the holdout can only see differences of about ±0.03–0.05 on days 1–3 and
  ±0.07–0.10 before launch.
- **The pre-launch photo gain is the part that carries over.** All photo features vs none is +0.043 before launch
  (3/4 seeds), close to the windows' +0.062 (0.566 vs 0.504). The network's share is +0.026, against +0.030 on the
  windows (0.566 vs 0.536).
- **This differs from the early-winner loop's port (E126).** There the same network cost −0.037 on days 1–3
  against that loop's previous model, [−0.080, +0.012], lower on all 4 seeds. Against photos without the network it
  cost −0.046. Its base model is stronger: its no-network holdout score is 0.667,
  ours 0.614. The network may add less, or overlap with what that model already reads. Either way, the network's
  day 1–3 contribution is the fragile part of the photo recipe in both loops.

## The money that holds up (E31)

The network does not fail here, so the photo-value figures stay. At Villoid's size photos are worth +0.96 / +0.94
points of achievable gross margin with 2- / 4-week reorders (E16). Over five replica samples with real weekly sales
the figure is +0.98 (0.77–1.14) / +1.11 (0.94–1.25) (the early-winner loop's E114 on this model's dumps). **The
conservative floor:** without the network, photos are still worth **+0.73 / +0.73 points**, about 76% of the full
figure (`photo_value.py nomlp`, `photo_value_nomlp.txt`). On full H&M that is +0.81 / +0.98 (66%). Quote
**+0.7 to +1.0 points** (about 0.45–0.6% of sales) if the network's in-sample gain is not trusted.

## The lesson for the keep rule

The network was chosen on the same 7 windows it was scored on, out of a long line of variants. These include
E10m–E10z, the probe inputs, folds and bag sizes, E11–E12, and the seed and realisation checks. A rule like
"+0.004 and no more than 2/7 windows down", applied again and again to the same windows, picks up winners whose
edge is partly luck: the winner's curse. A trained probe adds two more risks. It can fit patterns specific to the
windows' seasons. And its GPU realisation noise (±0.003) is as large as the bar. Both loops saw this: the network
was the most tuned component, and it is the one whose day 1–3 gain didn't show out of sample.

## A proposed inner check that never touches the holdout

1. **Nested selection inside each window.** For every outer window, split its training launches in time. Use the
   last 8 weeks of launches whose outcome is complete as an inner validation slice, and train on everything before
   them. A component is switched on for that window only if it helps on the inner slice. The outer 7-window score
   then measures the selection rule itself, with no outcome from the outer window ever used. A component is kept
   if this nested score clears the bar.
2. **Confirmation windows.** Pick variants on 4 design windows, say the odd ones. Confirm the winner once on the
   other 3, with the paired bootstrap interval's lower bound above zero.
3. **Count the tries.** Log how many variants each family tried, and raise the bar with the count. Require seed and
   realisation stability (two seeds, both positive) before the confirmation run.
4. **Keep the holdout for decisions that ship.** Score it at most once per shipped default.
