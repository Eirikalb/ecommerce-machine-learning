# Budget scenarios for a market shift

*For the CRM lead. Villoid replica, five samples, the C112 year's 13 four-weekly waves of the 5% value list (28-day cap, 10% holdout), 10% win-back, 50% margin, 35% returns, €409 per data unit. "Plan" = the churn model's level. "True" = the level the market actually delivers. The list is picked by the plan, as it would be. Sources: `budget.py`, `analysis_fresh_level.md` (C141), `analysis_nowcast.md` (C131).*

The plan's churn level averages 66% of the active base. On the four fresh dates the true level was off by −11 to +7 points in the two COVID windows (C141).

| true level vs plan | value at risk per 8-week window | the 5% list: margin a year at 10% | customers a €1 contact pays for, per wave | what the plan says |
|---|---|---|---|---|
| 10 points lower | €100k (-21%; €98k – €101k) | €9.8k (-23%; €9.5k – €10.1k) | 1,029 (969 – 1,095) | 1,678 |
| 5 points lower | €112k (-11%; €110k – €114k) | €11.2k (-12%; €10.9k – €11.5k) | 1,333 (1,274 – 1,410) | 1,678 |
| as planned | €126k (+0%; €124k – €128k) | €12.7k (+0%; €12.4k – €13.1k) | 1,678 (1,620 – 1,771) | 1,678 |
| 5 points higher | €140k (+12%; €138k – €143k) | €14.3k (+13%; €14.0k – €14.8k) | 2,050 (1,998 – 2,141) | 1,678 |
| 10 points higher | €156k (+24%; €154k – €159k) | €16.1k (+26%; €15.7k – €16.6k) | 2,437 (2,386 – 2,516) | 1,678 |

In brackets: the change against the plan, and the lowest and highest of the five samples.

**When to re-plan** (full H&M, weekly from Oct 2019 to Jul 2020; the plan is the market nowcast at the window's start. A week in, the share of the active base that has bought again gives the first-week nowcast. Re-plan to it when it differs from the plan by more than θ):

| θ (points) | weeks it fires (41) | level error before → after (mean, points) | of the 12 weeks the plan missed by > 5 points, caught |
|---|---|---|---|
| 2 | 12 (29%) | 3.5 → 3.1 | 5 |
| 3 | 7 (17%) | 3.5 → 3.0 | 4 |
| 4 | 1 (2%) | 3.5 → 3.5 | 0 |

On the four fresh dates (C141), with θ = 3: 2019-11-22: plan -0.2, signal +0.1 → keep the plan; 2020-01-17: plan -1.3, signal -1.9 → keep the plan; 2020-03-13: plan -10.1, signal -7.6 → keep the plan; 2020-05-08: plan +1.5, signal +4.5 → keep the plan (points against the actual level).

**The rule:**
1. **Budget a range, not a point.** Plan the level from the market nowcast, or from the same weeks last year where they exist. Carry the ±10-point rows as the low and high case: value at risk −21% to +24% a window, and the 5% list's margin €9.8k to €16.1k a year at 10% win-back.
2. **One week into each 8-week window, re-check.** Compare the first-week nowcast, built from the share of the active base that has bought again, with the plan.
   - If it is more than **3 points** away, re-plan the window's value at risk and the size of any paid contact list.
   - On H&M that fired in 7 of 41 weeks and cut the level error from 3.5 to 3.0 points. It caught 4 of the 12 weeks the plan missed by more than 5 points.
3. **Do not expect it to catch a shock.** At the lockdown date the first week still looked like the plan (−7.6 against −10.1 points), so the rule did not fire on any fresh date. The range in point 1 is the real protection.
4. **Keep the list itself.** Who is on it does not depend on the level; only its euro value does, and the number of customers worth a paid contact. That number moves from about 1,000 to 2,400 a wave across ±10 points, so re-size a paid-social budget, not the email list.

