# Spotting next season's best sellers after 1–3 days: what it is worth

*A one-page summary for buyers and management. Tested on two years of H&M's public sales log (31.8M purchases)
as a stand-in for our own data. Details: `REPORT.md`. The shortest version, with every number sourced:
`V3_SUMMARY.md`.*

## The question

A new product has been on sale for one to three days. Will it be one of the department's best sellers (top 10%)
over the next seven weeks? Today the usual answer is "look at what sold the most so far". We compared that rule
with a model that also uses the product's photo, description, price, earlier colours of the same style, and who
bought it.

## The headline for a Villoid-sized online retailer

We shrank H&M to a Villoid-like business: **online purchases only, 2% of customers** (445,000 purchases over two
years; a typical new product sells 1 unit in its first three days and about 2 in weeks 2–8). Then we retrained and
re-ran everything (`make_villoid_replica.py`, `villoid_eval.py`, `villoid_plan_sim*.md`):

Means over five independent Villoid-sized samples (range in brackets). The model is the default model, the one
before E117 (E117 failed the untouched holdout; see "On data it never saw" below). Margins use each product's own
weekly sales, and each rule buys at its best pre-buy share:

| | Rule of thumb | Model | Gain |
|---|---|---|---|
| Share of winners' future sales captured, days 1–3 | 38% | **48%** (45% before any sale) | **+10 points (9–11), 7 of 7 periods in every sample** |
| Winners spotted after 1 day (of every 10; original sample) | 1.2 | **1.8** | |
| Season gross margin, 2-week reorders (both rules best at 90% pre-buy) | 47.5% | **50.3%** | **+2.8 points (2.7–3.0)** |
| Same, 4-week reorders (both best at 100%: buy everything before launch) | 47.4% | **49.6%** | **+2.2 points (2.2–2.3)** |
| 40% of brands on drop-ship / consignment terms (the rest as the row above) | 49.4% | **52.9%** | **+3.5 points (3.1–4.0)** |
| All brands on drop-ship terms | 52.7% | **58.0%** | **+5.3 points (5.1–5.5)** |
| Season budget split across departments (vs last year's shares) | 44.0% | **46.9%** | **+2.9 points (2.5–3.2), 24 of 25 periods** |
| **Both: department budgets by the forecast and model buying, vs last year's shares and counting, 2-week reorders** | 42.4% | **47.6%** | **+5.2 points (5.0–5.8), 25 of 25 periods** |
| Same, 4-week reorders | 42.3% | **46.9%** | **+4.6 points (4.3–5.1)** |

*Reorders are sized with a count-based (Poisson) rule, which beats a smooth forecast range in 7 of 7 periods at
this scale (+0.5 to +0.6 points). Every figure, with its source run, is in `CASE_NUMBERS.md` §1. E117 gave +3.0 /
+2.5 / +3.8 / +5.6 / +2.7 / +5.2 / +4.7 on the same rows, but is not used (E126).*

At this size the model's edge in *ranking* products is as large as at H&M, but it is worth less in the season
P&L. With one or two sales per product there is little for a late reorder to aim at. Pre-buy 90% or more and let
the model do most of its work **before launch** (the pre-launch forecast alone captures 45%). The more brands sell
on flexible terms, the more the model is worth.

**Why the pre-buy is so high (E108).** Real sales are front-loaded: on the replica, week 2 brings 21% of the seven
weeks' units and week 8 only 10%. At one or two units per product they also jump from week to week. So a late
reorder arrives after much of the demand has gone. Earlier versions of this brief spread demand evenly over weeks
2–8. For the model before E117 that gave +3.3 / +2.8 points with a 70% pre-buy, or +3.1 / +2.9 over five samples
with each rule at its best share. With real weekly sales, a 70% pre-buy and a 4-week supplier would make that
model *lose* 1.2 points. **Size the pre-buy for the lead time.**

**What changes at Villoid's scale.** The model ranks new products just as well at a fiftieth of H&M's online
volume, about 11 points ahead of the rule of thumb. But with one or two sales per product, much less of that
ranking turns into margin. The gap is information, not mechanics: whole-unit stock and a one-unit minimum cost
nothing, and the model captures 5–7% of the margin a perfect forecast would. The margin gain grows with volume and
then levels off (original sample, demand spread evenly, so the levels are about half a point high; the pattern
across volumes is the point):

| Online volume (share of H&M's customers) | 2% | 5% | 10% | H&M, all channels |
|---|---|---|---|---|
| Typical weeks 2–8 units per product | 2 | 3 | 5 | 47 |
| Ranking edge (share of winners' sales captured) | +11 | +12 | +10 | +9 |
| Season margin gain, 90% pre-buy, 2-week reorders | +2.5 | +3.2 | +3.3 | +3.2 |
| … with reorders sized by a Poisson rule | **+3.0** | **+3.5** | **+3.9** | +3.5 |

So at Villoid's size, plan with about +2 to +3 points of gross margin from the model, rising by roughly half a
point to a point as volume doubles or triples. Size reorders with a count-based (Poisson) rule rather than a smooth range: with so few units,
that alone adds half a point.

**What Villoid's data must have.** Removing one ingredient at a time at this size: product photos are worth the
most (without them the ranking drops 1.1 points, the pre-launch forecast 1.5). Then come the department's history
and season, price, and earlier colours of the style. The early-sales refinements that help at H&M (pooling a
style's colours, counting repeat buyers) add nothing at one sale per product. In short: **good photos, clean
product attributes and prices, and a style ID linking colours** matter more than clever use of the first days' sales.

**Photos in money, once most stock is bought before launch (E114).** The photo models from the images study were
run on the five samples, on real weekly sales, in departments with 30+ launches per period. The product photos
retailers already have are worth **+1.0 points of gross margin with a 2-week supplier and +1.1 with a 4-week one**
(range 0.8–1.3). That is about a third of the model's whole gain at the 4-week lead, where everything is bought
before launch. The images study's model also beats the one in this brief's figures: +3.2 points against +2.3 at a 4-week lead.
**We tried its photo features in this model (E117) and took them out again.**
- **On the 7 test periods** they raised the ranking score from 0.619 to 0.630 over four seeds (+0.011, interval
  +0.002 to +0.020; E120).
- **On the untouched August 2020 period** they did worse at every one of four seeds: 0.621 against 0.658 for the
  model without them (−0.037, interval −0.080 to +0.012; E126).
- **The cause is the photo + text network**, not the better photo embedding. Without the network (photos only) the
  holdout score is 0.667, and the network costs 0.046 there (interval −0.087 to −0.001).
- **Ruled out:** a coverage gap (photo coverage 99.9%, the same as every period) and leakage (every probe is fitted
  on training launches only).
- **Most likely:** the network learns from the lockdown months without the down-weighting the pre-launch model
  gets, and leans on what sold then.

The money barely depends on it: on the Villoid-sized samples E117 added +0.2 to +0.3 points within departments and
nothing with both levers. **All money figures in this brief and in `VILLOID_WORTH.md` use the model without
E117.** We also tested photos-only (the better embedding without the network) on the 7 periods (E129). It is not
better than the model in this brief: 0.618 against 0.619 over four seeds (−0.001, interval −0.012 to +0.010), ahead
in 4 of 7 periods. So the model stays as it is. On the 7 periods all of E117's gain came from the network, the part
that failed out of sample.

**What tracking product views would be worth (simulation).** The model reaches only about 6% of the margin a
perfect forecast would, because one or two sales say little. Views, add-to-basket and conversion are far richer.
We simulated a day-1 "views" signal of different quality: a noisy copy of each product's true demand, measured by
its correlation r with that demand. We added it to the model on the Villoid-sized replica.

Season margin gain over the rule of thumb on each product's real weekly sales, each rule at its best pre-buy
(E111):

| Day-1 views signal | none | weak (r = 0.3) | moderate (r = 0.5) | strong (r = 0.7) |
|---|---|---|---|---|
| Ranking edge over the rule of thumb (points) | +11 | +17 | +23 | +34 |
| Margin gain, 2-week reorders | +2.9 | +3.7 | +5.3 | **+8.8** |
| Margin gain, 4-week reorders | +2.2 | +2.4 | +3.1 | +4.4 |
| Margin gain, all brands on drop-ship terms | +5.5 | +7.0 | +9.8 | **+15.5** |
| Best pre-buy share for the model (2-week) | 90% | 80% | 80% | 70% |

*Simulated: the signal is built from the true outcome plus noise, to price data Villoid does not yet have. Original
sample. With demand spread evenly, as in earlier versions, the 2-week row read +3.3 / +4.7 / +7.7 / +13.0.*

Views arrive after launch, so they pay only through what is ordered after launch. Real demand is front-loaded, so
a reorder that lands in week 4 or 6 has missed much of it. A moderate views feed therefore adds:
- +2.4 points with a 2-week supplier;
- +0.9 with a 4-week supplier;
- **+4.3 when brands ship on drop-ship terms** (order after day 2, on hand for week 2).

**Capturing product views and add-to-basket per product from day one is the most valuable data investment, but
only alongside fast or flexible supply.** The two multiply each other. Views with 4-week suppliers are worth little.

**Log placement with the views (stress test, simulation).** Real views partly reflect where a product was shown,
not only how much people want it. We multiplied the moderate (r = 0.5) views signal by a placement "exposure"
(demand spread evenly, so read the "kept" column; on real weekly sales the clean gain is +5.3):

| Placement in the views signal | Margin gain, 2-week reorders | Kept of the clean gain |
|---|---|---|
| None (clean) | +7.7 | 100% |
| Random placement, moderate (σ 0.5) | +7.3 | 95% |
| Random placement, strong (σ 1.0) | +6.5 | 84% |
| Placement on the buyers' own favourites (σ 1.0) | +7.9 | ~100% |

Placement the model can predict, because it follows the same photo and description signals it already uses, costs
nothing: the model nets it out. Unrecorded, haphazard placement costs up to a sixth of the gain. So **record where
each product was shown (homepage, newsletter, category position) next to its views**, and the model can correct
for it. *Caveat: in this simulation placement does not itself raise sales; in reality it does, which makes
logging it even more important.*

## The headline at H&M scale: what it is worth in a realistic season

A realistic buying set-up: most stock is bought before launch, and the rest is reordered after two days of sales
and arrives two or four weeks later. Each department's total buy is set right, so only *when* and *on which
products* differ. Gross margin as a share of the best possible, averaged over seven two-month periods:

| | Supplier lead time 2 weeks | Lead time 4 weeks |
|---|---|---|
| Rule of thumb (pre-buy split evenly, reorder by sales so far), at its best pre-buy share | 58.2% (pre-buy 70%) | 57.3% (pre-buy 90%) |
| **Model (pre-buy by the pre-launch forecast, reorder by the early forecast), at its best share** | **61.9% (pre-buy 50%)** | **60.3% (pre-buy 90%)** |
| Gain | **+3.7 points of gross margin** | **+3.0 points** |

- **Recommendation:** with a 2-week supplier, pre-buy about 70% and let the model place the rest after two days
  (about half if demand were spread evenly). With a 4-week supplier, pre-buy about 90%, and most of the gain then
  comes from the pre-launch forecast.
- **Across departments:** splitting the season's budget by the model's pre-launch forecast, instead of last year's
  department shares, adds **+2.8 points** of gross margin (5 of 5 periods; a perfect split would add 5.6).
- The much larger numbers further down (+11 to +19 points) assume all stock is placed after two days with no lead
  time. That is the ceiling, not the expected case.
- *Update with the improved pre-launch forecast (E49):* at 90% pre-buy and a 4-week lead time the gain is now
  **+4.1 points** (61.3% vs 57.3%).
- *The current model on H&M's own weekly sales (E109):* the table above spreads demand evenly and uses an older
  pre-launch forecast and reorder rule. With today's model, Poisson-sized reorders and each product's real weekly
  sales, the gain is **+4.9 points (2-week supplier; pre-buy 70%) and +4.4 (4-week; 90%)**, against +5.2 / +4.8
  if demand were even. H&M's sales are flatter and much less noisy than a small retailer's (17% of the seven
  weeks' units in week 2, 12% in week 8), so the weekly pattern costs under half a point here.

**Supplier terms are worth more with the model.** Suppose some brands sell on drop-ship or consignment terms: no
pre-buy, delivery a week after the order, and unsold units returned at 80% of cost. The rest stay on 90% pre-buy
with a 4-week lead time.

| Departments on drop-ship / consignment terms | 0% | 20% | 40% | 60% | 100% |
|---|---|---|---|---|---|
| Gross margin, rule of thumb | 57.3% | 56.9% | 55.4% | 55.7% | 54.7% |
| Gross margin, model | 61.3% | 63.0% | 64.4% | 66.0% | 68.7% |
| **Gain** | +4.1 | +6.1 | +9.0 | +10.3 | +14.0 |

Flexible terms do nothing for the rule of thumb, which has no forecast to place a late order with. With the model,
every 20% of the range moved onto flexible terms adds about 2 points of gross margin. Practical limits barely bite:
capping any one product's pre-buy at 1.5× the department's usual depth costs nothing, because the forecast never
asks for more. Being too cautious does cost, though. Reordering only where the low end of the forecast range beats
the stock left loses 1–7 points against simply following the forecast.

| | Rule of thumb: sort by sales so far | Model |
|---|---|---|
| Winners spotted after 1 day (of every 10 the department will have) | 1.8 | **2.6** |
| Share of winners' future sales in the top 10% we flag, day 1 | 49% | **60%** |
| Days of sales the rule of thumb needs to match the model's day-1 call | – | **about 5 days** |
| Precision of a day-1 "likely winner" flag (top 10% of the department) | 18% | **27%** (2.5× chance) |

- **It held on data it never saw.** The last launches available (August 2020) were used for nothing else and have a
  4-week outcome. On them the model captured **66% of winners' sales against 53%** for the rule of thumb (four seeds:
  0.649–0.666). This period is also what ruled out E117, which captured 62% there (E126).
- **It is a ranking, not a crystal ball.** Three in four flagged products do not become top-10% sellers, and most
  winners are not flagged on day 1. Use it to decide where to look first and where to reorder, not to bet a buy.

## What it is worth in stock decisions

- **Reorders.** With 70% of stock bought before launch and 30% reordered after two days, a reorder guided by the
  model sells about **1.5% more units** than one guided by sales so far, and 3 points more of demand than an even split.
- **Setting the whole in-season stock after two days** (assuming each unsold unit costs 0.4–1.0 of the margin of a
  sold one), the model's forecast ranges earn **about 49% of the best possible gross margin, against 30%** for
  spreading the same stock by sales so far. It wins in every one of the seven periods tested.
- **Forecast ranges you can plan with.** For each product the model gives a low / likely / high estimate.
  Calibrated, 8 in 10 outcomes land inside the range, which is half as wide as what a department's history alone
  would give.

**A season P&L, product by product (seven two-month periods).** Price 1, cost 0.40, leftovers to an outlet at 0.20
after week 8. *Naive rules*: split stock by sales in the first 2 days, and mark down the worst 20% at week 4, even
granting perfect knowledge of which they are. *Model rules*: stock from the model's ranges, plus an early markdown
of the model's worst 20%. Gross margin as a share of the best possible:

| Period launched | Jun–Jul 19 | Aug–Sep 19 | Oct–Nov 19 | Dec 19–Jan 20 | Feb–Mar 20 | Apr–May 20 | Jun–Jul 20 |
|---|---|---|---|---|---|---|---|
| Naive rules | 42% | 45% | 49% | 53% | 49% | 44% | 43% |
| Model rules | 60% | 52% | 53% | 61% | 56% | 61% | 61% |

**+11 points of gross margin on average, ahead in every period.** Almost all of it comes from stocking. Early
markdowns do not pay. H&M's own markdowns show demand rising about as much as price falls (elasticity ≈ −1), so
a 33% markdown keeps revenue roughly flat while using up stock that would otherwise fetch 0.20 at the outlet.
Spotting losers early works: 40% of the model's bottom-20% flags are bottom-20%, against 31% for sales so far. But
that is better used to stop reorders than to cut prices.

*Re-checked at Villoid size (E105, five samples)* with the churn study's markdown response, which is stronger
(elasticity −1.55: a 25% cut lifts demand 1.56×). Cutting the model's bottom 30% by 25% from week 3 still costs
**2.2 points** of gross margin, ahead of nothing in 0 of 35 periods. Cutting the rule of thumb's bottom 30% costs 3.3.
The model's picks lose less because they hold fewer real sellers. A cut raises weekly revenue only 17% (0.75 ×
1.56) and uses 56% more stock. So it pays only where stock would otherwise go to the outlet, and is a pure loss on
every unit that would have sold at full price. Even cutting the true bottom 30% adds only +0.2. Cutting exactly the
overstocked products would add +1.1, but neither the model nor a week-2 sell-through rule finds them (−0.2 and −3.9).
H&M itself first cuts only 11% of these launches by week 8. **Use the early-loser signal to stop reorders, not to
mark down.** Splitting a style's stock across its colours goes the
same way: the model's split sells 86% of demand, an even split 84%, and a split by each colour's first sales only 80%.

**How sure is the +11 points?** Change one assumption at a time and the gap stays between +8 and +13:

| Assumption | Low end → gap | High end → gap |
|---|---|---|
| How much a leftover hurts vs a lost sale (critical ratio) | 0.5 → +8.4 | 0.8 → +12.8 |
| Outlet price for leftovers | 0.10 → +12.6 | 0.40 → +8.5 |
| Markdown depth | 20% → +12.1 | 50% → +10.1 |
| Price sensitivity (elasticity) | −0.6 → +11.3 | −1.6 → +11.2 |

It drops below +5 only when several things line up at once: leftovers sell well at the outlet (0.40), markdowns
are deep and work (50%, elasticity −1.6), and lost sales are cheap (ratio 0.5). Then it is +1.8.

**Supplier lead time matters most.** If 70% is bought before launch and a reorder arrives in week 2, the model
adds +3.7 points; if it arrives 2 / 4 / 6 weeks after the decision, +3.2 / +2.2 / +0.8. The faster the
replenishment, the more early sales are worth. With fast, small first buys (nothing committed up front) the gain
is +15 points at no delay and +7 at four weeks.

**Before any sale (assortment planning).** From the photo, description, price point, earlier colours and season
alone, the model's top-10% picks become winners 22% of the time, against 9% by chance and 16% from attributes alone.
They capture 52% of winners' sales before a single unit is sold (attributes alone: 44%).

**When to decide, and when the plan is wrong (E57, E58).** The model is ahead whatever the reorder day (day 1 to
day 14). Its edge narrows from about +4 points on day 1 to +3 by day 14, because by then sales so far tell most of
the story. With a 1–2 week supplier, waiting up to two weeks still pays for both rules (an even-demand assumption
flatters waiting; real fashion demand is front-loaded). With a 4-week supplier, decide by day 7. If each
department's total buy is off by ±10–25%, the model's gain stays between +3.0 and +3.8 points (between +6.3 and
+8.8 with 40% of departments on drop-ship terms). Setting department totals from the pre-launch forecast beats
last year's shares by 2.7 points.

**A daily sheet for buyers (E59, `BUYER_SHEET.md`).** One command lists every product launched in the last three
days with its chance of becoming a department top-10% seller, a weeks 2–8 range, a target stock and the top 3
reasons. The chances are calibrated (E60): products the sheet gives 25% become winners 25% of the time.

## Does it work for a much smaller retailer?

Yes, with one big condition. We shrank H&M to 2%, 5% and 20% of its customers, closer to a Norwegian e-tailer's
volume. The model's lead over the rule of thumb stayed the same (about +10 points of winners' sales captured), even
when a typical product sells one unit in its first three days. At that volume, the photo, description and history
do most of the work.

**The condition: it must know the brand.** For a brand we have never sold, the model is no better than the rule of
thumb. It learns per brand what a winning photo, price and description look like. Given the brand's first 12 weeks
of sales it starts to beat the rule of thumb, and after 26 weeks it has closed about half the gap to a brand it
knows well. For new brands, rely on sales so far for the first season.

## What would make it much better

The sales log shows only purchases: a median of 2 sales per product in its first three days. The real limit is
information, not modelling. In order of value:

1. **Product views, add-to-basket and conversion in the first hours.** This is far richer than 1–3 purchases.
2. **Stock per size and sell-outs.** A product that sold out on day 10 looks like a weak seller today.
3. **Returns.** A best seller by gross units may be a returns problem.
4. **Marketing exposure and placement.** Was it on the homepage or in the newsletter?
5. **Several photos per product,** including on-model shots. One photo already gave the biggest single gain.

## Is it predicting demand, or H&M's own decisions?

H&M rolls its best sellers out to stores and pushes them on site, so "sales" partly reflect H&M's choices. We
checked how much of the model's edge that explains:
- Scored on online sales only (no store rollout), the edge is unchanged: +8.5 points vs +8.9.
- Leaving out the products H&M rolled out to stores in weeks 2–3 *raises* the edge, to +10.8.
- Without the inputs that mostly reflect H&M's decisions (which colours were launched together, the online share,
  earlier colours' sales), 84% of the edge remains.

So the signal is mostly the product and its buyers, not H&M's rollout. The money holds too:
- **At H&M scale,** with store sales taken out of the outcome, the margin gain is +4.7 points (2-week reorders)
  instead of +5.0.
- **At Villoid scale,** a model that uses only the product and the customers (no H&M decision signals) still adds
  +2.5 / +2.1 points (2- / 4-week reorders, five samples, real weekly demand), against +2.8 / +2.2 for the full
  model, and +2.1 to +4.9 across the drop-ship mixes.

**Does it beat the merchandisers?** H&M's own call to roll a product out to stores (made in weeks 2–3, with
up to 20 days of sales) is the closest proxy for a buyer's decision. The model's day-2 call, using only product and
customer signals, is more accurate:

| | Best sellers among flagged | Best sellers caught | Winners' sales captured |
|---|---|---|---|
| H&M's rollout (days 7–20) | 16.5% | 28% | 36% |
| **Model, day 2, top 15% per department** | **23%** | **38%** | **46%** |

The two pick different products (only 22% overlap); flagging what either one picks catches 54% of best sellers.
The model would be a second opinion that sees more winners earlier, not a replacement for the buyer.

**What that is worth in stock (E135).** We priced four ways of buying with the department budget held fixed, on
online sales. The buyer's call is again H&M's rollout, a proxy for a buyer decision rather than one. Here the buyer
gets it already at the pre-buy, which flatters the buyer:
- **Full H&M:** the model alone gains +4.3 points of margin with 2-week suppliers (+3.5 with 4-week). The buyer's
  call alone gains −0.7 / −0.0. Combining them costs margin there.
- **Villoid size (the replica):** the model alone gains +1.5 / +0.8 on these launches. Letting each product take the
  larger of the model's and the buyer's quantity, then scaling all of them back to the budget, gains +1.7 / +1.7. It
  beats the model alone in 24 and 31 of 35 periods.
- **Don't protect the buyer's picks at full depth** and cut only the rest (+0.9 to +1.9). That loses to the model
  alone in three of the four cases and ties in the fourth.

**How a buyer would use it.**
1. Start from the model's quantities.
2. Raise any product you believe in to your own quantity.
3. Take the extra evenly from the whole department, including from your other picks.
4. Keep the model's total for premium lines, underwear, nightwear and accessories, but choose the items inside them
   yourself. The model's item choice there is worth only 0.1–0.2 points. The budget it moves out of them is worth
   about 0.5 (E136).

The buyer's real decisions will be logged in shadow mode (`SHADOW.md`), which prices this properly.

**How stable is the money?** Across five independent Villoid-sized samples of H&M's customers, with real weekly
demand and each rule at its best pre-buy, the gain is +2.8 points (range 2.7–3.0) with 2-week reorders and +2.2
(2.2–2.3) with 4-week. With all brands on drop-ship terms it is +5.3 (5.1–5.5). At 4 weeks it is ahead in 34 of the
35 periods across the samples.

It is +2.9 points (2.7–3.2) with 30+ launches per period and a 2-week supplier. It is smaller in small departments:
+1.3 (0.4–1.8) with fewer than 15, and about +1 with a 4-week supplier. Where the gain sits by department, product
group and price band is in `VILLOID_WORTH.md` §2e (E124). The top departments change with the season. Five
departments picked from earlier seasons carry about half the gain. The top 20% (about 70% of demand) carry
three-quarters of it, in the test windows and on the August 2020 holdout (E128). A first phase should therefore
cover the top 20% of departments, not a five-department pilot.

The conservative version (product and customer signals only) is +2.5 (2.4–2.8) and +2.1 (2.0–2.3). Value each
unit at its margin plus the new customers it brings (the churn study's lookup, 10–26% extra per unit), and the full
model's gain is +2.6 / +2.1 instead of +2.8 / +2.2. It is a little smaller because the lookup puts more value on
pricier products, where the model is weakest.

The most conservative combination is product and customer signals only, each unit valued at margin plus
new-customer value, real weekly demand, five samples. It gives **+2.3 points (2.2–2.6) with 2-week reorders and
+1.9 (1.7–2.2) with 4-week**, and at 4 weeks it is ahead in all 35 periods. Pooling the reorders of small
departments with their siblings adds +0.4 (0.3–0.5) in those departments, but almost nothing overall.

**Conservative range for Villoid:** +1.9 to +2.8 points of gross margin at 2–4-week supplier lead times, from
buying within departments. It is **+4.4 to +5.2** if the season's department budgets also move from last year's
shares to the forecast (E113). The two levers add up: the combination is slightly more than the sum of its parts.
Every figure, its range and its source run are in `CASE_NUMBERS.md`.

**In accounts form (`VILLOID_WORTH.md`)**, the conservative model raises season gross margin on the goods it buys
by **+4.4% to +5.4%** if the department plan is already right, and **+10.4% to +11.7%** if department budgets
follow last year's shares today. A plan already half-way to a forecast gives +5.0% to +6.2% (E119).

Those goods are not all of the business. On H&M, new launches in their weeks 2–8 in the departments the
simulation covers are **32% of a year's sales value**. Carry-over and never-out-of-stock basics, and the rest of the
first season, are not priced (E118). Applied to that share of Villoid's 244.4 MNOK gross margin:
- with the simulation's unit cost of 0.40, the model is worth about 3.5–9.2 MNOK a year (conservative model, 2–4-week
  suppliers, plan-right to last-year's shares);
- **at a cost calibrated so that the counting retailer realises Villoid's 47.2% gross margin (0.365, outlet 0.20),
  it is about 2.6–8.1 MNOK a year** (E123, E127). That is the figure to plan with.

That figure assumes no returns, and fashion e-commerce returns a lot.
- **With 25–35% of units returned, it is about 1.4–7.2 MNOK** (E139). Returned units resold in season fill some of
  the rule of thumb's stock-outs, and Villoid's 47.2% margin then implies a lower unit cost.
- **Stock-outs hidden in the sales data push the other way, but only a little:** 2.8–8.7 MNOK once uncensored
  (E138).
- **Villoid's return rate is the most important number to get** before quoting this (`VILLOID_WORTH.md` §2g).

The within-department range was +2.2 to +3.3 under the even-demand assumption of earlier versions. It rises to
+4.4 to +5.3 with all brands on drop-ship terms. A day-1 views feed (simulated) takes it to +3 to +9 with a 2-week
supplier, and +7 to +15 with all brands on drop-ship terms.

Two things can't be separated from purchases alone: on-site promotion, and stock-outs. The Villoid figures above are online-only, so they already
exclude store rollout. Logging placement and stock is what would close the remaining gap.

## Running it

- **Shadow mode first (`SHADOW.md`).** For at least one full calendar month the model runs daily next to the buyers,
  and its pre-buys and reorders are logged but not placed. Eight weeks after the month, its decisions, the buyers'
  and the rule of thumb's are replayed on the actual sales.
  - **Go live if** the model's margin gain is at least +1.0 point and clearly above zero, and the model is no worse
    than the buyers.
  - **Otherwise** pool three months before deciding.
  - In the backtest a full month at Villoid's size reads +2.4 points (month-to-month sd 1.4) and passes about 4 times
    in 5. Three months pass about 19 times in 20 (E134).
  - A short month does not work. The 18 days of August 2020 read +1.2 points with an interval of −2.8 to +5.5.
- **The model is the one in this brief.** A leaner version without launch waves, weather and buyer signals (E132)
  is half as heavy to run and needs no weather or customer-level data. But it is lower on both checks: −0.002 on the
  7 test periods and −0.008 on August 2020, at every seed. Use it only if those data are missing.
- `villoid_pipeline.md`: the daily run end to end (data in, forecasts, the buyer sheet, reorder quantities).
- `MODEL_CARD.md`: inputs, outputs, accuracy with intervals, where it fails (notably the most expensive fifth of a
  department, where it is worse than the rule of thumb), biases, and what to monitor.
- **Retrain monthly.** A model up to 2 months old loses nothing measurable; at 6 months it gives up about a sixth
  of its edge.

## Caveats

Training on the lockdown months does not hurt the early-sales calls, but it makes the before-launch forecast worse
(it learns a "normal" that wasn't). Exclude such periods from pre-launch planning models.
Tested on H&M, not on our data. Spring 2020 lockdown launches showed no edge. Demand is measured as sales, which
H&M's own stock already capped. Sizes are not modelled; markdowns only in the simple P&Ls above (E37, E105).
Most margin figures spread demand evenly over weeks 2–8; real, front-loaded weekly sales lower the Villoid gain by
about half a point and call for a higher pre-buy (E108).

## Appendix: why it flags what it flags (Jun–Jul 2020 launches, after 1 day of sales)

What sets a product apart from the rest of its department on day 1, by share of the model's explanation:
**the photo (22% with the photo-style dimensions), share bought online (12%), sales against similar launches that
week (7%), price against the department (7%), colour (6%)**. Of the 20 products the model was most confident
would win, 9 did (by chance 2); of the 20 it was surest would flop, 10 ended in the bottom fifth (by chance 4).

| Product (department) | Day-1 units | Top 3 reasons | Outcome |
|---|---|---|---|
| Pluto slacks (Trouser) | 5 | ↑ photo · ↑ sales vs similar launches · ↑ pattern | winner |
| Tuna short (Dress) | 9 | ↑ photo · ↑ sales vs similar launches · ↑ price vs dept | winner |
| Orlando push-up bra (Lingerie) | 21 | ↑ photo · ↑ sales vs similar launches · ↑ colour | winner |
| Bird top (Fancy jersey) | 22 | ↑ photo · ↑ sales vs similar launches · ↑ colour | flop |
| Didi dress (Dress) | 1 | ↓ price vs dept · ↓ photo · ↓ price | flop |
| Ritva dress (Jersey fancy) | 1 | ↓ price vs dept · ↓ price · ↓ dept's month | flop |
| Dandelion (Dresses) | 3 | ↓ photo · ↓ colour · ↓ share online | top 23% (missed) |

The full list of 40 is in `shap_appendix.md`. The explanation comes from a slightly simpler version of the model
(without the style-level summaries, 0.005 lower), because those summaries bundle the other signals and explain
nothing to a buyer.
