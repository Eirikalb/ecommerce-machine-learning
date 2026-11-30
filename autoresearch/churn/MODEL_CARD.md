# Model card: customer churn and value models (`churn_train.py`, C35 configuration)

*Tested on the H&M public purchase log (Sep 2018 – Sep 2020) as a stand-in for our own data, and on a
Villoid-sized replica (online only, 2% of the customers). Numbers: `analysis_modelcard.md` (`modelcard.py`),
`analysis_drift.md` (`drift.py`), `analysis_villoid.md`, `analysis_level.md`, `analysis_loyal_stoppers.md`,
`analysis_bgonly.md`, `analysis_lifetime.md`, `analysis_nowcast.md`, `analysis_seqmodel.md`.*

## What the models do

| model | output | used for |
|---|---|---|
| churn classifier | P(no purchase in the next 56 days), for every customer who bought in the last 180 days | ranking; with a level shift, budgets |
| value model (L2 on log spend) | log of the next 56 days' spend | ranking customers by future spend |
| money model (Tweedie) | expected spend in the next 56 days | money totals, bidding |
| contact list | expected lost value = P(churn) × the customer's spend over the last 180 days | whom to contact first |

**Intended use:** ordering active customers for retention contact (messages, holdout-tested incentives) and
estimating the value at risk. **Not for:** decisions about an individual customer that carry legal or similar
effects (credit, pricing to a person, refusing service); predicting *why* a customer leaves; customers with no
purchase in the last 180 days (they are outside the population).

## Inputs

All computed at the scoring date T from data before T only.

- **Purchase history** (day, customer, article, price, channel): recency, purchase days and spend over windows from
  2 weeks to a year, time-decayed versions, gaps between purchases and "overdue" ratios; channel mix and its shift;
  share bought on discount; department and product mix, whether the favourite department is fading from the
  assortment; the same 56-day window a year earlier.
- **BG/NBD and Gamma-Gamma** (Fader, Hardie & Lee 2005), refitted at every date: P(alive), expected purchases, mean
  spend.
- **Customer attributes:** age; club, newsletter and fashion-news flags. *These are a snapshot from the end of the
  data (Sep 2020), not point-in-time*: in a deployment they must be read as of T.
- **Postal code:** the excess churn of earlier customers at the same (very granular) code, from outcomes that had
  ended by T, and the code's size. One placeholder code (120k customers) is neutralised.
- **Products:** for each product and article, how much more often than average its past buyers churned (outcomes
  ended by T).
- **Market state:** the online share of recent sales and units against a year earlier (the same for everyone).

## Training

The four most recent 56-day cutoffs whose outcome ended before T, 150,000 customers sampled per cutoff (600k rows).
Classifier: LightGBM, DART boosting (learning rate 0.1, drop rate 0.1, skip-drop 0.5), 400 rounds, 63 leaves,
minimum 200 rows per leaf, feature and row sampling 0.8, L2 1.0. Value models: 300 rounds of gradient boosting
(L2 on log1p spend; Tweedie with power 1.5). One fit takes about 4 minutes and 2.5 GB on a laptop (3 threads).

## Performance

Six test dates from Oct 2019 to Jul 2020 (four of them in COVID), each scored by a model that saw only data
before it; 0.70–0.73M active customers per date, churn 56–63%.

| date | customers | churn rate | mean predicted | PR-AUC [95% interval] | ROC-AUC | ECE | 5% list reaches (of the value at risk) | value Spearman | money total / actual |
|---|---|---|---|---|---|---|---|---|---|
| 2019-10-22 | 723k | 58.4% | 55.7% | 0.820 [0.819, 0.821] | 0.778 | 0.027 | 20.5% | 0.50 | 1.09 |
| 2019-12-17 | 730k | 60.4% | 57.5% | 0.836 [0.835, 0.837] | 0.782 | 0.029 | 21.6% | 0.49 | 1.22 |
| 2020-02-11 (COVID onset) | 698k | 63.4% | 59.4% | 0.839 [0.838, 0.840] | 0.761 | 0.041 | 20.5% | 0.46 | 0.92 |
| 2020-04-07 (lockdown) | 704k | 63.2% | 63.7% | 0.835 [0.834, 0.836] | 0.758 | 0.005 | 20.4% | 0.45 | 0.83 |
| 2020-06-02 (reopening) | 710k | 55.6% | 62.1% | 0.810 [0.808, 0.811] | 0.783 | 0.066 | 21.4% | 0.50 | 0.81 |
| 2020-07-28 | 734k | 60.6% | 57.5% | 0.839 [0.838, 0.840] | 0.786 | 0.031 | 20.7% | 0.50 | 1.07 |
| **mean** | | 60.3% | 59.3% | **0.830** | 0.775 | 0.033 | **20.9%** | 0.48 | |

Intervals: Poisson bootstrap over customers, 200 draws. The base rate is about 0.60, so PR-AUC 0.83 is a lift of
about 1.4× over random. A random 5% list reaches 5% of the value at risk.

**Against simple rules** (mean of the six dates): PR-AUC model 0.830, RFM logistic regression 0.770, recency
0.725; the lead over RFM is +0.049 to +0.092 per date, each with a paired 95% interval of about ±0.001. A second
seed gives 0.82944 (first 0.82967).

**On four fresh dates** never used in development (2019-11-22, 2020-01-17, 2020-03-13, 2020-05-08; C139,
`fresh.py`, `analysis_fresh.md`; trained only on outcomes known before each date, nothing tuned on them):
- **Full H&M:** PR-AUC 0.824 against RFM 0.769, BG/NBD 0.801 and recency 0.724. The lead over RFM is +0.055
  (+0.036 to +0.076 per date, every paired interval above 0), against +0.060 on the six dates. The 5% list reaches
  20.7% of the value at risk.
- **Replica:** 0.839–0.842 against RFM 0.796–0.803, a lead of +0.039 to +0.046 per sample (six dates +0.036 to
  +0.042).
- About a tenth of the H&M edge does not carry over. The ranking holds.
- **Which steps generalise** (C140, each removed from the final model on the fresh dates): neighbours (+0.0037)
  and customer attributes (+0.0024) hold on every date.
  - Same season last year, DART and market state come out at −0.0002 to −0.0005 on H&M, which is noise. Their
    logged gains were +0.0008 to +0.0009, just over the merge bar. DART still helps at Villoid's size (+0.006).
  - The model is unchanged, since dropping steps on these dates would be tuning on them.
- **The default stays, after a pre-registered test** (C142; `PREREG_C142.md`, committed before the run;
  `analysis_simplify.md`).
  - The test: the final model without those three steps, on the six original dates over two seeds.
  - It lost 0.0019 PR-AUC, with no date within the 0.0005 noise bar, so it was not accepted and no fresh-date
    confirmation was run.
  - Why keep the default: the three steps are worth +0.0019 on the dates they were chosen on and about zero on new
    ones. Their value lies somewhere between 0 and +0.002, and that uncertainty is not a reason to change.
  - The cost is fit time: 173 s against 27 s for the classifier, almost all of it DART. At Villoid's size DART is
    clearly worth it (+0.0064).
- **Keep rule from now on** (C144, `program.md`): the early-winner loop's six parts. Two seeds; 5 of 6 windows up;
  a gain on the last two windows; bundles part by part; a replica scoring; a fresh-date check before anything
  reaches the money.

**Calibration.** Within a date the probabilities are close to the diagonal (ECE in the table). The date's overall
level is not: the mean prediction misses the actual rate by 3.3 points on average (−4.0 to +6.5). Shifting the
probabilities to the right level (one logit shift; ranking unchanged) cuts the ECE from 0.033 to 0.010 and the error
of the expected lost value from 7.6% to 1.7% (`level.py`). Take the level from the commercial plan or from the same
weeks last year: that missed by 2.7 points over the 20 weeks of 2020 where a year earlier exists, against 5.4 for the
last observed rate (C131, `nowcast.py`). Revise it after the window's first week and carry a ±3–4-point band.
That band held on the two pre-COVID fresh dates but not on the two whose windows cover a COVID shock (C141,
`analysis_fresh_level.md`). There the raw model was off by −11.0 and +7.0 points (−22% and +18% of the
value-at-risk budget), and the market nowcast by −10.1 and +1.5. In a market shift, budget for scenarios rather
than one level.
- **Scenarios (C143, `BUDGET_SCENARIOS.md`):** ±10 points of churn move the value at risk per window by −21% to
  +24%, and the 5% list's margin from €9.8k to €16.1k a year. Re-check after the window's first week; re-plan if
  the first-week nowcast is more than 3 points off. That catches 4 of 12 large misses, not a shock.

**Value models.** The log-spend model ranks 56-day spend at Spearman 0.48; the money (Tweedie) model's total is
within −19% to +22% of actual spend per date, and its top 10% holds 36–41% of the spend.

**At Villoid's size** (replica, 10–12k active customers): PR-AUC 0.852 against RFM 0.814 (+0.030 to +0.047 per
date, every interval above 0); BG/NBD alone 0.837. The value-ranked 5% list reaches 20.5% of the value at risk with
the model, 20.5% with BG/NBD, 19.9% with RFM.

**The simple implementation.** BG/NBD × trailing spend, refitted monthly, earns the same year of retention money as
the full model on five replica samples (+0.2%, C127). Stronger classic models do not replace it (C130): Pareto/NBD,
BG/NBD per tenure or first-basket band and a 12-month fit reach PR-AUC 0.829–0.840 against 0.835, but move the
year's money by €60 or less on average at 10%, against an €881 range across samples. Gamma-Gamma spend in place of
trailing spend loses reach (18.2% against 20.3%).

**A model borrowed from a bigger business** (C133, `borrow.py`, `analysis_borrow.md`). The full model fitted on full
H&M and applied as is to the replica, with every feature from the replica's own log, ranks its customers better
than the replica's own model on all five samples (PR-AUC 0.855 against 0.848 at the C112 wave dates; 5% list reach
20.8% against 20.3%) and misses the level by 3.3 points once shifted to the replica's own churn rate (own model
4.0). The year's money moves by +€231 at 10% (+1%), inside the samples' range. H&M's BG/NBD parameters do not
transfer (PR-AUC 0.832, level off by 7 points). The donor is the same retailer, so this is an upper bound.

## Where it fails

- **Loyal customers who simply stop** (12+ purchase days a year and top-20% spend: 8–9% of the base, churn
  12–21%). Within this segment PR-AUC is only 0.24–0.35 (ROC-AUC 0.67–0.70): their last months look like
  stayers'. Shrinking baskets, lower prices, channel switches, lengthening gaps and narrowing departments add
  nothing (`analysis_loyal_stoppers.md`). So does a GRU over each customer's last 52 weeks (C132): alone it ranks
  below the gradient-boosted model at all six dates; blended in, it lifts the segment's PR-AUC by about 0.001 and
  lowers the overall PR-AUC at four of six. This is the most valuable miss: those who reach the value-ranked list
  get there through their spend, not through a churn signal.
- **Single-purchase newcomers** (23% of the base, churn 86%): ROC-AUC about 0.65 within the group. The model can
  rank them only weakly; a second-purchase programme matters more than the score.
- **The churn level.** Within a date the probabilities are well calibrated, but the date's overall level misses by
  3.3 points on average, 4.0 at the COVID onset and 6.5 at the June 2020 reopening. Purchase history cannot
  predict those shifts: a level forecast from recent activity missed the onset by 8 points (`analysis_level.md`).
  Market signals known at T barely beat the last observed rate (3.5 against 4.0 points every week), and buying in
  the window's first week brings it to 3.0 (C131). Ranking is unaffected; budgets are not.
- **The placeholder postal code** (one code with 120k customers, 3–7% of the base, churn 81–93%): a registration
  route without an address. Its postal statistics are neutralised; the customers are scored from their purchases.
- **Purchase data only.** At PR-AUC about 0.83 the model has run out of signal in purchases; returns, browsing,
  email engagement and service contacts are not in the data.

## Biases and fairness

Pooled over the six dates (`analysis_modelcard.md`). The probabilities are calibrated within every slice (mean
prediction within 3.5 points of the actual rate, usually within 1.5). Who ends up on the list is another matter:

| slice | share of the base | ROC-AUC within | share of the value at risk | share of the 5% list |
|---|---|---|---|---|
| age < 25 | 26% | 0.756 | 21% | 14% |
| age 25–39 | 36% | 0.769 | 42% | 52% |
| age 40–59 | 31% | 0.781 | 32% | 30% |
| age 60+ | 6% | 0.799 | 5% | 4% |
| mostly online | 67% | 0.788 | 78% | **96%** |
| mostly in store | 33% | 0.735 | 22% | **4%** |
| one purchase day in 180 | 41% | 0.693 | 26% | 14% |
| placeholder postal code | 5% | 0.782 | 4% | 2% |

- **Channel is the largest skew.** Customers who buy mostly in store hold 22% of the value at risk but get 4% of
  the list. Their individual spend is lower (a store basket averages €24, an online one €50), so few rank in the
  top 5% by expected lost value, and the model ranks them less well (ROC-AUC 0.735 against 0.788). A store-led
  retention programme needs its own list, ranked within the channel.
- **Age follows spend:** 25–39-year-olds are over-represented on the list (52% against 42% of the value at risk),
  under-25s under-represented (14% against 21%). Age is an input, so the model can treat ages differently;
  ranking quality rises with age (ROC-AUC 0.756 under 25, 0.799 over 60). If a campaign must not differ by age,
  rank without the age feature and compare the lists.
- **Postal code** carries neighbours' past churn. The rate is computed from outcomes, not from who lives there,
  but a granular postal code can stand in for income or origin. It is worth about +0.003 PR-AUC (C10, C20); for
  uses where that matters, drop it (at Villoid's size it adds nothing: −0.0002 without it).
- The **snapshot attributes** (club, newsletter) are from the end of the data; read them as of the scoring date in
  production.
- No protected attributes (gender, ethnicity) are in the data; none can be checked directly.

**Responsible use: who the list contacts** (C135, `listmix.py`, `analysis_listmix.md`; a group is flagged when its
share of the list is more than twice, or under half, its share of the active base)

| group | Villoid replica, the C112 year's lists (5 samples) | full H&M, the 5% list (6 dates) |
|---|---|---|
| age 25–39 | 1.36× | 1.43× |
| age < 25 / 60+ | 0.57× / 0.61× | 0.52× / 0.64× |
| first purchase < 13 weeks ago / 52+ weeks ago | 0.52× / 1.27× | 0.55× / 1.10× |
| postal code shared by 1, 2–5, 6–20, 21+ customers | 1.00–1.12× | 1.03–1.12× |
| the placeholder postal code (no address) | **0.36×** | **0.40×** |
| buys only in store / mostly in store | (online only) | **0.08× / 0.28×** |
| buys only online | (everyone) | 1.40× |

- **No group is over-contacted by more than 2×.** The list leans to 25–39-year-olds and long-standing customers
  because they hold more of the value at risk (45% and 41% of it on the replica against 38% and 37% of the base).
- **Under-contacted, beyond what their value explains:** store-only shoppers on H&M (1.9% of the list against 14% of
  the value at risk) and the placeholder postal code (1% of the list against 1.9% of the value at risk on the
  replica). New customers,
  under-25s and over-60s sit just above the 0.5 line.
- **What to do:** treat the value list as a spend-ranked tool, not a fair share of attention. New customers are
  covered by the day-14 nudge (C114), not the list; a store-led or youth campaign needs its own list ranked within
  the group; report the list's make-up each wave (the monitoring table below), and if a campaign must not differ by
  age, rank without the age feature and compare.

## Drift, retraining and monitoring

Each date's model was also scored at every later date without refitting (`drift.py`, `analysis_drift.md`; 15
frozen pairs). Features and their statistics were recomputed at the scoring date, as a deployed pipeline would.

| model age | pairs | PR-AUC lost by not refitting | 5% list reach lost (points) | level error, frozen / refit (points) |
|---|---|---|---|---|
| 8 weeks | 5 | −0.0018 | −0.12 | 4.4 / 3.4 |
| 16 weeks | 4 | −0.0016 | −0.09 | 5.4 / 3.5 |
| 24 weeks | 3 | −0.0022 | −0.10 | 3.5 / 3.3 |
| 32 weeks | 2 | −0.0015 | −0.03 | 2.5 / 4.8 |
| 40 weeks | 1 | −0.0020 | −0.12 | 1.2 / 3.1 |

- **Not refitting costs about 0.002 PR-AUC and 0.1 point of list reach, and the cost does not grow with age**
  over 40 weeks. What drifts (BG/NBD fits, neighbours' and products' churn rates, the market state) is refreshed
  in the features every time the model scores. What a refit adds is the latest outcomes, not freshness.
- **Shocks are the exception.** At the April 2020 lockdown every model fitted before it lost 0.0035–0.0057. At
  the June reopening the models fitted in February and April did as well as the refit or slightly better (0.8108
  and 0.8100 against 0.8097): the refit's newest outcomes were the lockdown weeks. The 2019 models lost
  0.0016–0.0031 there.
- **Refitting does not fix the level:** refitted models still miss the date's churn rate by 3.1–4.8 points.
- **Cadence:** score weekly with fresh features; refit monthly (a fit takes 4–6 minutes) and at once after a
  market shock, checking each refit against the previous model on the latest cohort with a known outcome; set the
  level from the commercial plan every wave. A save-and-reload check gave identical scores (0.8202, 0.8385).
- **Reproducible bit for bit** (C134, `REPRO_CASE.md`): a fresh copy of the code with an empty cache re-ran the six
  H&M windows, the five replica samples and all 260 weekly refits of the C112 year; every prediction and every
  headline number came out identical.

**What to monitor**

| what | how | act when |
|---|---|---|
| ranking quality | every scored base gets its outcome 56 days later: the model's PR-AUC lead over the RFM baseline on that cohort, and the 5% list's reach | lead below +0.03 (normally +0.05 to +0.09), or reach below 19% (normally 20.4–21.6%). Raw PR-AUC moves ±0.015 between dates with the market, so it is not the alarm |
| churn level | mean predicted churn against the realised rate of the cohort scored 56 days ago, and against the commercial plan | off by more than 3 points: shift the level (one logit shift) before budgeting |
| inputs | weekly share of active customers, online share, mean basket, the share with a placeholder or missing postal code and age, BG/NBD parameters | any moves more than its usual week-to-week range (e.g. a market shock): refit at once |
| the list's make-up | channel, age band and frequency band shares of the contact list against the base | a large shift with no change in the business |
| holdout | win-back measured on the randomised holdout of every wave | the measured win-back, not the assumed 5–10%, goes into the euro figures |
