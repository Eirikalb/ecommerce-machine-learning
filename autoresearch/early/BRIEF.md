# Spotting next season's best sellers after 1–3 days: what it is worth

*A one-page summary for buyers and management. Tested on two years of H&M's public sales log (31.8M purchases)
as a stand-in for our own data. Details: `REPORT.md`.*

## The question

A new product has been on sale for one to three days. Will it be one of the department's best sellers (top 10%)
over the next seven weeks? Today the usual answer is "look at what sold the most so far". We compared that rule
with a model that also uses the product's photo, description, price, earlier colours of the same style, and who
bought it.

## The headline

| | Rule of thumb: sort by sales so far | Model |
|---|---|---|
| Winners spotted after 1 day (of every 10 the department will have) | 1.8 | **2.6** |
| Share of winners' future sales in the top 10% we flag, day 1 | 49% | **60%** |
| Days of sales the rule of thumb needs to match the model's day-1 call | – | **about 5 days** |
| Precision of a day-1 "likely winner" flag (top 10% of the department) | 18% | **27%** (2.5× chance) |

- **It held on data it never saw.** On the last launches available (August 2020, used for nothing else), the model
  captured 63% of winners' sales against 53% for the rule of thumb.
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

## Caveats

Tested on H&M, not on our data. Spring 2020 lockdown launches showed no edge. Demand is measured as sales, which
H&M's own stock already capped. Sizes, lead times and markdowns are not modelled.
