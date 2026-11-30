# V3 summary: the early-winner model for Villoid, on one page

The model forecasts each new product's weeks 2–8 sales before launch and after 1–3 days, and turns that into
pre-buy and reorder quantities. It was tested on H&M's data: 7 rolling test periods (June 2019 – July 2020), an
untouched August 2020 period, and a Villoid-sized replica (2% of H&M's customers, online only, five samples).
CN = `CASE_NUMBERS.md`, VW = `VILLOID_WORTH.md`, SH = `SHADOW.md`.

## What was kept, and what failed the untouched period

| change | 7 test periods | August 2020 | status |
|---|---|---|---|
| **Default:** photos (ViT-B/32), launch waves, buyer signals, weather, the pre-launch model | 0.619 (CN §11) | 0.658 (CN §8c) | **shipped** |
| E117: the images study's photo + text network | 0.630, +0.011 (CN §8c) | 0.621, lower at 4 of 4 seeds (CN §8c) | switched off |
| E129: the better photo embedding alone | 0.618 (CN §8c) | 0.667 (CN §8c) | not used: no gain on the 7 periods |
| E132: lean model, without launch waves, weather and buyer signals | 0.618, −0.002 (CN §1) | 0.650, −0.008 (CN §1) | fallback only |

- **What E117 taught:** the network carried all of E117's gain on the test periods (+0.012, 7 of 7 up) and lost
  the August period (−0.046 against photos only; CN §8c). No rule on the 7 periods catches that. Only a period that
  no decision has used does (CN §8c, E131).
- **The keep rule** (`program.md`) now asks for two seeds, gains in at least 5 of 7 periods and in the latest two,
  each part of a bundle judged alone, a second scoring the way a short new period is scored, and a fresh period
  before anything reaches the money.

## The planning range and what it assumes

**2.6–8.1 MNOK a year** (VW §2f; CN §1). That is +1.9 to +2.8 points of season margin within departments, or +4.4
to +5.2 when department budgets also follow the forecast (CN §1). With 25–35% of units returned it is about 1.4–7.2
MNOK (VW §2g). It assumes:
- **Margin and scope:** Villoid's 244.4 MNOK gross margin. The figure covers only new launches in their weeks 2–8,
  32.4% of a year's sales value. Carry-over and basics are not priced (CN §5d).
- **Costs:** a unit cost of 0.365 with leftovers sold at 20% in the outlet. At that cost a retailer buying by
  counting realises Villoid's 47.2% (VW §2d).
- **Suppliers:** 2–4 weeks from decision to delivery (VW §2f).
- **The low end** is a retailer whose department plan is already right. **The high end** is one that plans
  departments from last year's shares (VW §2f).
- **The conservative model:** product and customer signals only, nothing that encodes H&M's own decisions (CN,
  opening notes; CN §1).
- **The baseline is a rule of thumb, not Villoid's buyers.** On full H&M the model alone beat a buyer-plus-model
  policy. At Villoid's size, taking the larger of the two quantities added +0.3 to +0.8 points, with a proxy that
  flatters the buyer (CN §7b).
- **Where to start:** run the model on every product. Switching it off in premium lines, underwear, nightwear and
  accessories costs a third of the gain. Letting the buyer pick the items in those segments, inside the model's
  total, costs 0.1–0.2 points (CN §7c).

## Shadow mode before money (SH)

- **How it runs:** for one full calendar month the model runs daily next to the buyers. Its pre-buys and reorders
  are logged, not placed (SH §1–2).
- **How it is read:** 8 weeks after the month, the model's, the buyers' and the rule of thumb's decisions are
  replayed on the actual sales (SH §3).
- **What to expect:** a full month at Villoid's size reads +2.4 points (sd across months 1.4) with 2-week suppliers.
  Its 90% interval clears zero in about 4 months of 5 (SH §4).
- **Go-live rule:** go live after month 1 at +1.0 point or more, if the interval clears zero and the model is no
  worse than the buyers. Stop below −1.0. Otherwise pool three months (SH §5).
- **Error rates:** a worthless model passes about 1 time in 20. A model at the backtest's level passes about 4 times
  in 5 after one month, 19 in 20 after three (SH §5).
- **A short month is not enough.** The 18 days of August 2020 read +1.2 points, with an interval of −2.8 to +5.5
  (SH §6).

## The three data sources that would move the number most

1. **Views in the first hours** (simulated):
   - with 2-week suppliers the within-department gain goes from +2.9 to +3.7, +5.3 or +8.8 points for a weak,
     moderate or strong views signal;
   - with all brands on drop-ship, from +5.5 to +7.0, +9.8 or +15.5 (CN §8).
2. **The buyers' actual decisions.** The case is measured against a rule of thumb. Villoid's buyers may be better or
   worse than it, and the only stand-in for a buyer is H&M's store rollout (CN §7, §7b). Shadow mode logs the real
   decisions (SH §2).
3. **The return, cost and outlet rates.**
   - **Returns matter most.** The range assumes none. With 25–35% of units returned it is about 1.4–7.2 MNOK, and
     with 50% it is 0.9–5.3 (VW §2g; CN §5f).
   - The outlet: 3.1–9.9 MNOK if leftovers recover 10%, 2.1–6.6 MNOK if they recover 30% (VW §2f).
   - Using a 47% full-price margin as the unit cost would inflate the case to +22–24% on the high end (VW §2d).
   - Stock-outs hidden in the sales data work the other way, but only a little: 2.8–8.7 MNOK once uncensored
     (VW §2g).
