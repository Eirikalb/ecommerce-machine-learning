# Churn agenda: notes per bet

Score = mean churn AP over the 6 test windows (`churn_prepare.py full`). Merge bar: +0.0005 over the best full score
and no loss in more than 2 of 6 windows (full-run seed sd 0.00019).

| | full AP | ROC-AUC | lift | value ρ | worth_saving |
|---|---|---|---|---|---|
| recency rule | 0.7251 | 0.656 | 1.316 | 0.273 | 0.159 |
| RFM logistic | 0.7701 | 0.736 | 1.343 | 0.421 | 0.164 |
| starting GBDT, basic RFM (61e1364) | 0.8103 | 0.755 | 1.505 | 0.451 | 0.174 |

## C1. Probabilistic baselines (branch bet/C1): merged, full 0.817710 (+0.0072, 6/6 windows)

- BG/NBD (4 parameters, maximum likelihood with scipy on 150k customers seen before T, weeks, a transaction = a
  purchase day) gives P(churn) in closed form: 1 − P(alive) + P(alive) × P(no purchase in 8 weeks | alive).
  **Alone, unsupervised: AP 0.8034**, better than RFM logistic (0.7701) by 0.033 and recency by 0.078, and its ROC-AUC
  (0.760) and worth_saving (0.178) beat the starting GBDT's (0.755, 0.174). It needs no labels and takes 1–2 s.
- P(alive) alone is weak (screen AP 0.65 vs 0.79 for P(churn)): what matters is the purchase rate, not only whether
  the customer is still "alive".
- Fitting on the whole customer base (incl. long-dormant customers) matters: fitted only on customers seen in the
  last 365 days, screen AP fell 0.7915 → 0.7797. The model assumes the cohort includes the dead.
- Calibration: mean P(churn) 0.54 vs actual 0.60 at 2019-12-17 (it under-predicts the post-Christmas lull), 0.560
  vs 0.557 at 2020-06-02. The model has no seasonality; the GBDT on top learns it from the training cutoffs.
- **As GBDT features** (bg_p_churn, bg_p_alive, bg_e_purch, Gamma-Gamma mean spend, bg_value): full AP 0.8177
  (+0.0072 over the starting GBDT), ROC-AUC 0.767, value Spearman 0.451 → 0.472, worth_saving 0.174 → 0.182. Every
  window improved, the most at 2020-06-02 (+0.011) and 2020-07-28 (+0.009).
- Lesson: a 4-parameter model of "rate + dropout" summarises the history better than the 10 raw RFM features do;
  the tree model gains from a well-shaped prior on the individual purchase rate (shrinkage for customers with few
  purchases), which raw counts cannot express.

## C2. GBDT on rich RFM (branch bet/C2): merged, full 0.818252 (+0.00054 over C1, 5/6 windows)

- Added on top of C1: purchase days and spend over 1/2/4/8/26 weeks, exponentially decayed counts and spend
  (half-lives 7/28/90 days), inter-purchase-gap mean / sd / CV / last gap over 365 days, purchase rate, items and
  spend per visit, and the overdue ratios (days since last purchase ÷ mean gap, ÷ last gap, × rate, z-score).
- The gain is small and just over the bar: +0.0005, the most at 2020-06-02 (+0.0013) and 2020-07-28 (+0.0010),
  slightly negative at 2019-10-22 (−0.0006). Screen: +0.0001 (noise).
- Why so little: BG/NBD already encodes rate and dropout, and "overdue" is close to what BG/NBD's P(alive) computes
  (time since last purchase relative to the individual rate). Without C1, these features would likely carry most of
  C1's gain; on top of it they are largely redundant.
- More training data (300k customers per cutoff and all training cutoffs instead of 4 × 150k): 0.818561, +0.0003 more,
  below the bar, and 622 s instead of 411 s. Not kept. The model is not data-starved at 600k rows.

## C3. Trajectory (branch bet/C3): not merged, full 0.818247 (−0.000005)

- Least-squares slopes over six 28-day bins of purchase days, spend and items (absolute and relative to the mean),
  last 3 months vs the 3 before, basket-size slope and latest basket vs mean, active months: no change in any
  window (all within ±0.0004). Screen −0.0001.
- Lesson: the C2 window counts (1/2/4/8/26 weeks) and decayed counts already let the trees form any trend they need.
  Explicit slopes are a reparametrisation, not new information.

## C4. Mix and behaviour (branch bet/C4): merged, full 0.820136 (+0.0019 over C2, 6/6 windows)

- Discount share and mean price ÷ the article's max price in the year before T (the "full price"), online share
  over 90 days and its shift vs the 90 days before, number of departments / product groups / index groups bought in
  the year, and the favourite department's trend in the whole assortment (items in the last 28 days ÷ the 84 days
  before), the favourite's share of the customer's items, and the item-weighted trend of their department mix.
- Every window gained: +0.0012 to +0.0027 (largest in 2019-10-22 and 2019-12-17). Screen +0.0027 agreed.
- Gain importance on one screen window: the three department-trend features about 1.2% each, discount and price
  features about 0.8–0.9%, online share 0.9%. BG/NBD P(churn) alone is 35% of the gain; n_days_365 14%; 90-day
  decayed purchase days 12%; overdue 5%.
- Lesson: this is the first bet that adds information the purchase timeline does not hold: *what* a customer buys
  and whether the assortment still serves it. Fading-department exposure and bargain hunting both raise churn.
- The block now aggregates only the requested customers' rows (identical features, 2.5–6× faster): the first C4
  full run took 897 s.

## C5. Customer attributes (branch bet/C5): merged, full 0.823533 (+0.0034 over C4, 6/6 windows)

- Age, FN, Active, club_member_status, fashion_news_frequency: +0.0034, every window +0.0014 to +0.0054.
- Ablation, age only: 0.821739 (+0.0016). So age carries half of the gain; the newsletter / club / Active flags the
  other half (+0.0018).
- **Caveat: customers.parquet is a snapshot from the end of the data (Sep 2020).** The flags may postdate T. The
  gain does not grow toward the snapshot date (2019-10-22 +0.0043, 2020-07-28 +0.0032), and LEFT CLUB has only 467
  customers, so a large leak is unlikely, but the flags' gain is an upper bound. A retailer's CRM would have them
  point-in-time.
- Lesson: on top of behaviour, attributes add about a fifth as much as the behavioural features did over recency
  RFM (0.0034 vs the GBDT's 0.04 over RFM). Engagement flags (newsletter) are the closest proxy here to the email
  engagement a retailer would have.

## Operating note (session churn-v3, 2026-11-28)

The loop now runs on `claude/churn-v3-fbd311` linearly: a bet is a commit with a flag; discarded bets are switched
off by flag (HAZARD, SEGMENT, VALUE_MODE) rather than living on a separate branch. Full runs are split into two
3-window parts with `run_part.py part <tag> <windows>` (each < 590 s) and logged with `run_part.py combine`; the
harness file is unchanged and the combined row is identical to a one-shot full run (same commit, same per-window
results). `churn_train.py` dumps every window's predictions to `.cache/dumps/<DUMP_TAG>_*.npz`, and `analyze.py`
reads them for blends, calibration, segments, targeting, value and error analysis (post-hoc only).

## C6. Survival framing (bet/C6 commit + 8c8a7dd): not kept, full 0.823925 (+0.00039, 6/6 windows ≥ 0)

- Discrete-time hazard GBDT: one row per customer-week at risk over the 8 weeks after t (75k customers per
  training cutoff, about 5 rows each), label = first purchase that week, week index as a feature;
  P(churn) = Π(1 − h_k). Alone on screen 0.817175 (+0.0008 over the classifier), 50/50 blend 0.817326.
- Full blend: +0.0007, +0.0005, +0.0005, +0.0000, +0.0004, +0.0002 per window: consistent but below the 0.0005 bar,
  and it adds about 330 s per full run (1000 s, near the 1080 s watchdog). Off.
- Offline blend weights on screen: 0.25 classifier / 0.75 hazard 0.81739, 0.5/0.5 0.81733: flat; rank averaging the
  same. The two models carry nearly the same information; the hazard adds a little smoothing over the 8-week
  horizon (it sees *when* in the window people return, not only whether).
- Lesson: changing the target framing of the same features is a reparametrisation; it is useful as a product
  (a per-week survival curve, i.e. expected time to next purchase, for timing a contact) more than as a score gain.

## C7. Value-aware targeting: kept, full AP 0.823533 (= C5, bit-identical), worth_saving 0.182 → 0.250, 6/6 windows

- The harness targets by P(churn) by default. Contacting the top 10% by P(churn) reaches customers who churn 91% of
  the time but hold only 6.8% of the base's lost value (random: 10%): they are one-time, low-spend buyers.
- target = P(churn) × trailing 180-day spend = expected lost value under the harness's own definition:
  worth_saving 0.182 → 0.250 (+37%), every window +0.06 to +0.07; across the whole base the top 10% holds 32.7% of
  the lost value (5× P(churn) alone). The churn rate in that group is 55%: half of them would buy anyway.
- Alternatives (screen): P(churn) × E[spend | buys] (gamma GBDT on buyers) ws 0.225; geometric mean of the two
  0.249; P(churn) × predicted value 0.150. Trailing spend wins, partly because the harness defines lost value with
  it; E[spend | buys] is the more honest forward quantity and is close.
- Value model: Tweedie (p = 1.5) on spend and the hurdle (1 − p) × E[spend | buys] both *lose* value Spearman
  (0.456, 0.449 vs 0.485 screen), because L2 on log1p(spend) ranks better. But the log model is biased low in money
  (sum predicted / actual 0.35–0.55, a geometric mean), while Tweedie is within 0.87–1.31 per window (its error is
  the seasonal level shift). Kept: log model for `value` (ranking), and a Tweedie E[spend] alongside it
  (`value_raw` in the dumps) for bidding in money.

## C8. Segment-specific models (new vs established): not kept, screen 0.812976 (−0.0034)

- Separate GBDTs for tenure < 180 d (26% of customers, churn 82%) and ≥ 180 d. Every global/segment blend weight is
  worse than the global model alone (0.25 segment weight: −0.0002; 1.0: −0.0034).
- Lesson: the global GBDT already splits on tenure and frequency; splitting the data halves the rows each model sees
  and loses structure shared across segments (how recency relates to rate). Segments are for reporting, not models.

## C9. Seasonality, same window last year: merged, full 0.824406 (+0.00087 over C7, 0 windows lost)

- Purchase days and spend in [t − 365, t − 309) (the outcome window one year earlier) and in the 56 days before
  that, and their ratio. NaN when the window is before the data starts: training cutoffs before 2019-09-20 have
  none, so 2019-10-22 is unchanged (bit-identical) and the gain grows with how many training cutoffs have the
  feature: 2019-12-17 +0.0017, 2020-02-11 +0.0024, 2020-04-07 +0.0010, 2020-06-02 +0.0002, 2020-07-28 +0.00004.
- Screen +0.0005. The gain is largest where the outcome window has a strong calendar pattern (Christmas and the
  January sale; the spring). A retailer with 3+ years of history would get this in every window.

## C10. Postal-code neighbours: merged as C10c, full 0.826630 (+0.0022 over C9, 6/6 windows)

- Smoothed (m = 50) churn rate of the customer's postal code over the training cutoffs' labels, out-of-fold by cid
  for training rows, plus the code's size. C10a (test rows include their own past labels) screen +0.0024; C10b
  (test rows exclude their own rows: neighbours only) the same, +0.0025 screen, full **0.827506** (+0.0031):
  2019-10-22 +0.0023, 12-17 +0.0028, 02-11 +0.0053, 04-07 +0.0071 (lockdown), 06-02 +0.0008, 07-28 +0.0004.
- **Caveat found by `analyze.py compare`:** one postal code holds 120k customers (3% of the population in 2020-07,
  more earlier), churn 0.81: a placeholder. Inside every size bucket C10b gains only +0.0005 to +0.0009; most of
  its gain is *between* buckets, i.e. the model learns "placeholder code → churn". The customer table is a Sep 2020
  snapshot, so if addresses are wiped when accounts lapse, the flag leaks the future.
- C10c hides the placeholder (prior rate, median size): **0.826630, +0.0022 over C9**, 6/6 windows (+0.0021,
  +0.0019, +0.0031, +0.0047, +0.0015, +0.0001). Kept as the conservative best; C10b is an upper bound (status
  discard in results.tsv). The remaining gain is a genuine neighbour signal; codes are granular (median 4
  customers), so this is close to household / building level: people who shop together leave together.

## C11. Local activity now: not kept, full 0.827791 on top of C10b (+0.0003)

- Share of postal-code neighbours active in the last 28 days, their trend vs the 84 days before, their online share
  and its shift. No window moved by more than +0.0005 (lockdown 2020-04-07: +0.00004). The neighbour effect is a
  stable propensity, not "the local store closed this month".

## C12. Classifier capacity: not kept

- lr 0.03, 800 rounds, 127 leaves: screen −0.0025 (vs C10c screen 0.818046). lr 0.03, 700 rounds, feature
  fraction 0.6: +0.0001. With C2's "more data does not help", the model is saturated on these features.

## C13. Favourite-department churn rate: not kept, screen −0.00003

- Out-of-fold churn rate of the customer's favourite department. The C4 department-trend features already carry
  what the department says.

## State at hand-over (2026-11-28)

- Best: **C10c, full 0.826630** (commit e27c371 config; HEAD has the same config with C11–C13 off). Upper bound with
  the placeholder postal code: 0.827506 (C10b). worth_saving 0.251 (C7 targeting).
- Open ideas, each probably small: point-in-time CRM data (would replace the snapshot caveat), a market-level
  forecast feature to fix the calibration level (does not move AP), uplift modelling once contact data exists.

## Follow-ons (after hand-over)

- **Placeholder postal code** (`postal_check.py`, `analysis_postal_placeholder.md`): not a lapse-deletion leak.
  6.2% of placeholder customers buy in the last 28 days of the data (others 18%). 11–17% of placeholder churners
  buy again later. The share by first-purchase cohort is 4.4% (2018), 31% (autumn 2019) and 12–17% (2020), and the
  share per cutoff is flat at 3–7%. It is a registration-route attribute. C10b (0.8275) is admissible; C10c (0.8266)
  stays the quoted, portable figure.
- **Seeds** (best config): 0.826630 / 0.826540 / 0.826705, sd 0.00008 (status `noise` in results.tsv).
  **Bootstrap** (`results_ci.tsv`, bet best_ci): model AP ±0.0011 per window; model − RFM +0.046 to +0.087, each
  ±0.001. **COVID split:** pre-COVID 0.8260 vs RFM 0.7772 / recency 0.7295; COVID 0.8269 vs RFM 0.7666 / recency
  0.7229.
- **`target_customers.py`**: a 5% list by expected lost value covers 21.5% (2019-12-17) and 20.6% (2020-07-28) of
  the spend at risk, against random 5.0–5.1%, recency 3.2–3.6%, P(churn) only 3.1–3.5% and top spend 13–15%. Listed
  customers who bought anyway hold 10.5–10.8% of the next-56-day spend. Reasons come from SHAP on the classifier.
- **Loyal stoppers** (`loyal_check.py`, `analysis_loyal_stoppers.md`): the segment (≥ 12 days, top-20% spend) is
  7.5–9% of the base, churn 0.12–0.21, model AP 0.22–0.34, ROC 0.66–0.69. Basket items/spend shrink, visit rate,
  department breadth, price, channel switch and gap trend, each stacked on logit(p) and fitted on the previous
  window: AP gain ≤ +0.0002. Visit rate and department breadth correlate with churn (−0.07, −0.06), but the model
  already uses them (residual correlation has the opposite sign: the model leans on them slightly too much).
  No bet run: no candidate clears noise offline.

## C14. Six-month horizon (`horizon6m.py`, `analysis_6m.md`, `results_6m.tsv`): a second harness

- churn6 = no purchase in [T, T + 182); value6 = 6-month spend. Test dates 2019-10-22, 2019-12-17, 2020-02-11 and
  2020-03-24 (the last with 182 days of outcome); training cutoffs every 28 days from 2019-03-26 with
  t + 182 <= T (the most recent is 6–7 months old). churn_train unchanged; BG/NBD horizon 26 weeks. Base rate 0.356.
- churn6 AP: model **0.6848** (ROC 0.805), BG/NBD 0.6341, RFM logistic 0.5662, recency 0.5028.
- Value6: Spearman model log 0.601 / Tweedie 0.589 / BG/NBD × GG 0.543 / RFM ridge 0.521 / trailing spend 0.474.
  Share of actual 6-month spend in the predicted top 10%: model 0.377, BG/NBD × GG 0.373 (oracle 0.513). Totals:
  Tweedie 1.01–1.68× actual, BG/NBD 1.11–1.33× (the Oct–Dec 2019 dates over-predict: their outcome holds the
  spring-2020 lockdowns).
- Targeting: a 5% list by expected lost value covers 22.4% of the 6-month value at risk (BG/NBD expected lost
  value 22.0%, P(churn) only 6.9%, recency 5.8%, top spend 8.8%, random 5.0%); worth_saving 0.380.
- **The 56-day model ranks 6-month churn better** (0.6908 vs 0.6839 on the first 3 dates): fresher labels beat
  a matching horizon. Logit blend 0.25 × 6-month + 0.75 × 56-day: 0.6928. The 6-month model covers more value at
  risk (0.222 vs 0.206), so for lifetime-value targeting keep it.

## C15. Taste embeddings (CLIP ViT-B/32 image embeddings): not kept, full 0.826819 (+0.0002)

- PCA (16 dims) fitted per window on articles sold in the year before T. C15a: 8 PCs of the customer's mean,
  distance from the average taste, spread, drift of the last 90 days from the 275 before (1 − cosine), cosine with
  what sells in the last 28 days, projection on the sales trend. Screen +0.0002; full +0.00019, 5/6 windows up
  (−0.0001 … +0.0006), below the bar. Peak memory 2.56 GB.
- C15b: OOF ridge (alpha 10) from the 64-dim mean taste to churn, one feature: screen −0.0001.
- C15c: fit of the new arrivals (max and top-10 mean cosine to articles first sold in the 28 days before t):
  screen −0.0004.
- What people buy is already in the department mix (C4); how it looks adds nothing for churn. (In the image
  session the same embedding did help to predict which articles sell: supply, not demand.)

## C16. Sequence features: not kept, screen −0.00005

- OLS slope of log inter-purchase gap on its order, the last 3 gaps vs the earlier ones, and the last basket:
  all items on markdown, markdown share, size and spend vs the customer's usual basket, online share. Nothing:
  the C2 overdue ratios and decayed counts already hold the gap information.

## C17. Stack of GBDT + discrete-time hazard + BG/NBD: not kept, full 0.826958 (+0.0003, 2 windows lost)

- Logistic meta-learner on the three logits, fitted out of time: base models refitted on the older training
  cutoffs predict the latest one, the meta-learner is fitted there, then applied to the base models trained on
  all cutoffs. Meta weights GBDT 0.42–0.70, hazard 0.21–0.36, BG/NBD 0.08–0.26 (the sum < 1 shrinks the GBDT).
- Per window vs C10c: +0.0003, −0.0003, +0.0006, −0.0004, +0.0009, +0.0009. Offline from the same run
  (`analysis_c17_stack.md`): GBDT alone 0.82660, 0.5 GBDT + hazard 0.82684, fixed logit 0.45/0.35/0.2 0.82702.
  The GBDT already holds what the other two know.

## C18. Targeting economics (`economics.py`, `analysis_economics.md`)

- Per 1,000 contacts from a top-5% list, 50% margin, one basket = the base's mean spend per purchase day (assumed
  €40). Expected-lost-value list, 56 days: 551 churners, €64k value at risk; message (no incentive) +€1.6k /
  +€3.2k / +€6.4k at 5 / 10 / 20% win-back; €5 voucher −€0.8k / +€0.7k / +€3.6k, break-even 7.7% (6 months
  4.4%); 10%-of-basket voucher break-even 23.8% (6 months 12.8%). P(churn)-only list: +€0.5k for a message at 10%,
  break-even 40% with a €5 voucher. Random: break-even 42%.
- The incentive cost is the non-churners in the list (45%), who redeem it; heavy spenders have big baskets, so
  percentage vouchers are expensive. Next step for a retailer: a randomised holdout to measure win-back.

## C19. Product churn propensity: merged as C19b, full 0.827184 (+0.00055 over C10c, 6/6 windows)

- For each article: the excess churn (label − the cutoff's mean) of everyone who bought it in the 180 days before
  a training cutoff, summed over the cutoffs whose outcome ended before the row's own cutoff (`PROD_H`), so the
  training rows see exactly what the test rows see. Product level: S/(C + 30); article level shrunk towards its
  product (m = 30). Per customer: item mean over 180 days, last-basket mean, product max (C19), plus the article
  level mean and last-basket mean (C19b).
- Screen −0.00007 (the screen has a tenth of the buyers per product: a high-cardinality encoding needs the full
  data). C19 full 0.827104 (+0.00047; 5/6 windows); C19b full **0.827184** (+0.00081, +0.00068, +0.00030,
  +0.00058, +0.00010, +0.00086). Seed 1: 0.827271 (+0.00073 over C10c seed 1). Value Spearman 0.4793 → 0.4809.
- Contrast with C13 (favourite-department churn rate: nothing) and C15 (image taste: +0.0002): the signal is in
  who else bought the exact product, not in what kind of product it is or how it looks.
- Peak memory 2.73 GB (float32 stats, int32 indices; the first version peaked at 2.85).

## C20. Postal rate computed like C19: merged, full 0.827984 (+0.00080 over C19b, 6/6 windows)

- The C10 rate was out-of-fold by cid over the 600k sampled training rows. C20 computes it as C19 does: the
  excess churn of the whole population at every training cutoff whose outcome ended before the row's cutoff,
  summed and smoothed (m = 50), the customer's own past outcomes included; placeholder code hidden (excess 0).
  About 10× the support, and training rows see what test rows see.
- Per window vs C19b: +0.00027, +0.00053, +0.00158, +0.00173 (lockdown), +0.00034, +0.00034. Seed 1: 0.828255
  (+0.00098 over C19b seed 1). Harness selftest (predictions unchanged with all data from T deleted): ok.
- Peak memory 2.97 GB in the first part; freeing LightGBM's binned datasets after training cut it to ~2.0 GB
  (predictions unchanged).

## C21. Splitting C20 into neighbours and own history: not kept

- C21: neighbours-only rate + own past excess churn (m = 1) + own count of past cutoffs: screen 0.817585; C21b
  without the count 0.817826 — both below the C19b screen reference 0.818517 (C20 screen 0.820063). Explicit own
  history shifts between training rows (few past cutoffs) and test rows (many) and hurts.
- C21c, attribution: neighbours-only time-respecting rate, no own features: full 0.827801 (+0.00062 over C19b,
  −0.00018 vs C20). Most of C20's gain is the better neighbour estimate; own history inside the smoothed rate adds
  ~+0.0002.

## C22–C24: not kept

- C22 promotion and newness (units sold on the last / first purchase day vs the median day; share of items bought
  within 14 days of launch): screen 0.819805 (−0.0003 vs C20 screen 0.820063).
- C23 recency weighting of the training cutoffs (half-life 112 days): screen 0.818542 (−0.0015). Older cutoffs
  bring other seasons and regimes; down-weighting them hurts.
- C24 product and postal statistics also from the cutoffs halfway between the training cutoffs: screen +0.00005,
  full 0.828052 (+0.00007). The statistics have enough support already.

## C25. DART boosting for the classifier: merged, full 0.828836 (+0.00085 over C20, 6/6 windows)

- `boosting=dart`, drop_rate 0.1, skip_drop 0.5, lr 0.1, 400 rounds (value models unchanged). The harness screen
  budget (180 s) is too short for DART; `run_part.py --mode screen` runs screens under its own watchdog.
- Screen 0.821532 (+0.0015). Full per window vs C20: +0.00096, +0.00025, +0.00065, +0.00035, +0.00223 (reopening),
  +0.00068; ROC-AUC 0.7724 → 0.7735. Classifier time ~3× (a full run is 1340 s of window time in 3 parts).
- The first model-side change that helped (C12 capacity, C17 stacking did not): dropping trees during boosting
  keeps later trees from only correcting earlier ones, which matters with many correlated features.

## C26–C29

- C26a DART drop_rate 0.2: screen 0.821271 (−0.0003 vs C25 screen 0.821532), slower. Kept 0.1.
- C27 two bagged DART classifiers (seeds s, s + 1000): screen 0.821851 (+0.0003) at 2× classifier time: off.
- C28 renewal estimate from own gaps, P(gap > r + 56 | gap > r): screen 0.821538 (+0.000006): off.
- **C29 bug fix**, found when C14 was re-run with the C25 model (6-month AP fell from 0.684 to 0.660): the
  hidden placeholder code got the prior value even in training rows whose postal rate had no statistics (NaN),
  so in those rows the feature was a placeholder flag, and at test (where every code has a rate) a split at the
  prior sent about half of the customers down the placeholder branch. Now the placeholder stays NaN where the
  rate is NaN. 56-day harness: only the first two windows had such rows; full **0.828832** (C25 0.828836;
  windows 3–6 bit-identical). C29 is the reference best; C25's row is marked superseded.
- C14 re-run with C29 (`analysis_6m.md`, bet C14 row in `results_6m.tsv`): 6-month model 0.6842 (unchanged: its
  training rows have no product / postal statistics, since 182-day outcomes must have ended); the 56-day model
  ranks 6-month churn at 0.6959 (first 3 dates; 0.6908 with C10c); best blend 0.25 / 0.75 0.6961. 5% list covers
  22.7% of the 6-month value at risk.

## C30–C33 (screen reference for C29: 0.821374): not kept

- C30 weekly rhythm (weekend share, distinct weekdays, month-start share of purchase days): screen 0.821370.
- C31 6 training cutoffs × 100k (same rows, more seasons): screen +0.0005 (2020-06-02 +0.0010; 2019-12-17 has only
  4 cutoffs). C31b with 600k rows split over up to 6 cutoffs: full 0.828978 (+0.00015; −0.0003, 0, +0.0003,
  −0.0002, +0.0005, +0.0006). Older seasons help a little in the late windows, not enough.
- C32 DART + feature_fraction 0.6: screen 0.821134 (−0.0002).
- C33 monotone constraints (recency +, BG/NBD churn +, P(alive) −, F180 −, purchase days −): screen 0.821414
  (+0.00004).
- The model looks saturated at ~0.829 on purchase data: feature, data and model-side changes now move it by less
  than the seed noise of a full run.

## C34. Product-level excess log spend of past buyers: not kept, screen 0.821035 (−0.0003, vsp −0.0005)

## C35. Market state at the cutoff: merged, full 0.829674 (+0.00084 over C29, 5/6 windows)

- Two values per cutoff, the same for every customer: the online share of the items sold in the 28 days before t,
  and the units sold in those 28 days vs the same 28 days a year earlier (NaN before the data). The trees can
  condition customer signals on the regime (lockdown: online share up, volume down).
- Screen 0.822158 (+0.0008 vs C29 screen 0.821374; 2020-06-02 +0.0013). Full per window vs C29: +0.00016,
  +0.00069, −0.00015, +0.00056, **+0.00305** (June 2020 reopening), +0.00074. ROC-AUC 0.7735 → 0.7746, value
  Spearman 0.4814 → 0.4829. Harness selftest ok.
- With 4 training cutoffs the trees see 4 market values; a regime outside them falls into the nearest learned bin.
  It helps most where a training cutoff (2020-04-07, lockdown) resembles the test regime.

- C35 seed 1: 0.829437 (+0.00079 over C29 seed 1). Calibration level still misses at the reopening (0.621
  predicted vs 0.556 actual): the market features help the ranking, not the level.

## C36–C37 (C35 screen reference 0.822158): not kept

- C36 + the market churn rate of the last completed 56-day window and the online-share trend: screen 0.822034
  (−0.0001).
- C37 excess churn of the customer's channel × frequency segment in the last completed window: screen 0.821698
  (2019-12-17 +0.0003, 2020-06-02 −0.0012). At the reopening the most recent window misleads: it was the
  lockdown.

- C38 C31b (up to 6 cutoffs, 600k rows) on C35: screen 0.822449 (+0.0003; 2020-06-02 +0.0005, C31 alone gave
  +0.0010 there): the market state carries most of what older regimes added.
- C39 DART min_data_in_leaf 500: screen 0.822738 (+0.0006, both windows), but full on the first 4 windows −0.0004,
  +0.0002, +0.0001, 0.0000 vs C35: stopped (the screen has ~1/2 the training rows, so a fixed leaf minimum
  regularises it more). Lesson: screen gains from regularisation do not carry to the full data.
- Loyal-stopper analysis with the C35 model: segment AP 0.24–0.35 (C10c 0.22–0.34), ROC 0.67–0.70; no candidate
  signal adds anything on top (≤ 0).

## C40–C41 (C35 screen reference 0.822158): not kept

- C40 customer relative to the market (online share minus the market's; own 56-day share of the year's purchase
  days vs the market's): screen 0.822181 (~0).
- C41 MLP blend partner (numpy: torch and LightGBM load two OpenMP runtimes, and the process hung): inputs median-
  filled with missing flags, clipped, signed log, standardised; 256-128, dropout 0.1, Adam, 4 epochs; logit blend
  weight 0.25 fixed in advance. Screen 0.822738 (+0.0006); offline the MLP alone scores 0.8360 / 0.8050 on the
  screen windows (trees 0.8359 / 0.8085), logit correlation 0.98, blend flat for weights 0.25–0.5. Full, first 4
  windows vs C35: +0.0002, +0.0005, −0.0004, −0.0003: stopped. Second time a screen gain did not carry (C39).

## C42. DART for the log-spend value model (value side): not adopted

- AP unchanged by construction (0.8359 / 0.8085 on the screen, as C35). Value Spearman 0.4889 / 0.4923 →
  0.4897 / 0.4953 (+0.0019). It adds ~80 s per full window; worth switching on for a production bidding model,
  not inside the loop.

## C43. Recency and purchase days per channel: not kept

- Days since the last store / online purchase and purchase days per channel over the year. Screen 0.822705
  (+0.0005, both windows); full, first 4 windows vs C35: +0.0002, +0.0003, −0.0001, 0.0000: stopped.
- Third screen gain of ~+0.0005 in a row that did not carry to the full data (C39, C41, C43). At this level the
  screen (2 windows, a tenth of the customers) cannot separate a real +0.0005 from noise.

## C50. New-customer value from the first order (`newcust.py`, `analysis_newcust.md`)

- New customer: first purchase in the data on or after 2018-12-20 (812k). Features at the first purchase day: the
  first basket (items, spend, prices, markdown share vs the article's max price in the 365 days before the 28-day
  block, departments, product groups, index-group shares, online), age, postal-code size and neighbours' value
  (OOF), first-basket products' value (OOF), weekday, the day's volume vs the median day, market online share.
  Snapshot flags (club, newsletter, FN, Active) off by default: for new customers they encode later engagement.
- Rolling: test cohort = 28 days of acquisitions from A; train on cohorts acquired in [2018-12-20, A − 182)
  (6-month labels, outcome ended before A). 6-month test at 2019-08-27, 10-22, 12-17, 2020-02-11; 12-month test at
  2019-07-02 and 2019-08-27 with the 6-month-trained model (no 12-month outcome ends early enough).
- 6 months: Spearman 0.698 (first-order spend 0.694), top-10% capture 27.4% (27.2%; oracle 39.7%). Value per krone
  vs flat bidding with bids ∝ E[V]: model 1.55×, first-order value model (Tweedie on the order value alone) 1.50×,
  oracle 3.01×; bidding only for the top 20%: 2.13× vs 2.12×. Repeat value: Spearman 0.205 vs 0.140.
  12 months: Spearman 0.564 vs 0.554; per krone 1.45× vs 1.42× (oracle 3.00×); repeat Spearman 0.191 vs 0.134.
  The first order is 53% of 6-month value and 37% of 12-month value. Money level over-predicts 6-month value by
  8–25%. With the snapshot flags: Spearman 0.704, repeat 0.235.
- Naive proportional bids on raw first-order spend look better (2.06×) only because the raw spend is more spread
  out: proportional-bid lift = 1 + cov(score, V) / (E score E V) grows with the score's spread. The fair baseline is
  a calibrated E[V | order value].
- Diminishing returns (acquisitions of a type ∝ spend^0.5): bids ∝ E[V] give 1.17× / 1.16× (model / first-order
  model; oracle 1.49×) at 6 months, 1.13× / 1.13× (oracle 1.51×) at 12 months.
- Profile (6 months, cohorts Jan 2019 – Mar 2020): repeat value index 5+ items 1.48, top-quarter spend 1.55, 1 item
  0.72, all on markdown 0.80, age 25–39 1.19, peak-day acquisition 0.79, online first order 1.04 (store 0.92).

## C54. New-customer features for repeat value: adopted in C50

- Product and postal encodings on the repeat (after the first order) value, article age at purchase (mean days
  since the article's first sale, new-arrival share), and active customers at the same postal code in the 180
  days before the acquisition block (household). Repeat Spearman 0.205 → 0.240 (6 months), 0.191 → 0.208
  (12 months); total Spearman 0.698 → 0.706; per krone 1.55× → 1.58× (6 months), 1.45× (12 months, unchanged).
  The household count is the top repeat-value feature: 3+ other active customers at the code 1.15× repeat value,
  none 1.05× (the placeholder code's customers are lower).

## C55. Second-purchase timing for new customers (`newcust.py --profile`)

- Cohorts Jan 2019 – Mar 2020, followed 182 days: second purchase by day 7 10.7%, 14 15.1%, 28 21.3%, 56 30.0%,
  91 37.8%, 182 49.4%; median 38 days among those who return. Store first orders return more (53% vs 48%
  online), 5+ item orders sooner (median 34 days).
- Conditional: no second purchase yet at day 14 → 21.6% within the next 56 days; day 56 → 16.0%; day 112 → 11.6%.
  A smooth decay, no cliff.

## C60–C62: the parent's "C54–C57" (Villoid replica, win-back content), renumbered (C54/C55 were taken)

- **C60** churn on the replica (`replica.py`, `analysis_villoid.md`): model 0.8518 (seed 1 0.8511), BG/NBD 0.8371,
  RFM 0.8144, recency 0.7736; model − RFM +0.030 to +0.047 per date, all intervals above 0. Without postal and
  product statistics 0.8516. 5% / 10% lists by expected lost value: model 20.5% / 33.0%, BG/NBD 20.5% / 33.1%,
  RFM 19.9% / 32.6% of the value at risk.
- **C61** new-customer value on the replica (`newcust.py --data villoid --extra`): pooled 6-month Spearman 0.751
  vs first-order spend 0.774; per krone 1.63× vs 1.60× (oracle 2.98×), diminishing returns 1.20× / 1.20×. A
  model trained on 363 customers (12-month cohort 2019-07-02) degenerates to a constant.
- **C62** win-back content (`winback.py`, `analysis_winback.md`): 72k returners from the value-ranked list. First
  return basket: 4.7% repeat articles, 4.8% same product in another colour, 13.2% own top-2 departments, 23.5% own
  top-2 product types, 65.0% own index group, 17.6% new arrivals launched in the 28 days before T, 17.1% launched
  after T, 11.3% best sellers. MAP@12: own past articles 0.0095 > mix 2 0.0089 > mix 0.0087 > own departments
  0.0048 > own products in other colours 0.0039 ≈ global best sellers 0.0037 > new arrivals own taste 0.0030 >
  new arrivals by CLIP similarity 0.0018.
- **C63** REPORT: "What to put in the win-back message" and "At Villoid's scale".

## C70–C73: the parent's "C63–C66" (payback, promotions, small-scale economics), renumbered

- **C70** payback (`payback.py`, `analysis_payback*.md`): scale assumption 1 data unit = 4,700 NOK (mean basket
  ~460 NOK = €40, mean item 131 NOK; replica 141), gross margin 50%. Month-12 margin per new customer: 2019 Q1
  829 NOK (online 940, store 661), Q2 737, Q3 623; replica Q1 930, Q3 613. CAC 100 / 200 pay back in month 1 (the
  first order); CAC 400 in month 2–6 online, 5–8 store. Value-based bids on the 12-month cohorts (CAC 400): flat
  month 4–6 → ROAS or predicted-value bids month 1 (constant CAC; month-12 margin 849 / 856 vs 606), month 2–4 with
  diminishing returns (average CAC × 1.04–1.06).
- **C71** promotion responsiveness (`promo.py`): 30.3% of items are bought at a discount (replica 20.3%). On the
  value-ranked list, terciles 2% / 17% / 50%: win-back 35.8% / 51.6% / 48.6%, the model's predicted 37.0% / 52.1% /
  49.3%; weekly return rate in discount-heavy vs light weeks 1.15 / 1.15 / 1.19; first return basket on discount
  21% / 33% / 43%. Replica: 33.7% / 46.9% / 43.2% (predicted 32.3% / 44.8% / 42.6%), weekly ratios 1.01 / 1.27 / 1.10
  (noisy, ~540 per list).
- **C72** economics on the replica (`economics.py --data villoid --eur-per-unit 409`): 544 contacts per wave; per
  1,000: €74.8k value at risk, message +€1.9k / +€3.7k / +€7.5k, €5 voucher −€0.3k / +€1.4k / +€4.8k, break-even 6.0%
  (10% voucher 22.8%); holdout 4,450 per arm for a 5% win-back on the churn rate (1,118 for 10%, 280 for 20%).
- **C73** REPORT: "Acquisition payback", "Promotion-responsive customers and vouchers", the Villoid list table.

## C74–C76: launch audiences, launch emails, segments

- **C74** (`launch.py`, `analysis_launch*.md`): 1,200 launches (200 per 28-day window, six windows); customers active
  at the window start, features from before it; target = bought the article in its first 14 days. H&M (717k
  active, 29.7 buyers per launch): share of buyers in the top 1,000 / 5,000: department's frequent buyers 4.7% /
  12.0%, department last 90 days 3.4% / 9.9%, product type 3.2% / 9.0%, CLIP 1.0% / 3.7%, learned re-ranker
  (LightGBM on candidates, trained on the previous window's launches) 4.8% / 13.6%; random 0.14% / 0.70%. Replica
  (10.9k active, 1.7 buyers per launch), top 100 / 500: department 13.9% / 30.2%, learned 7.1% / 25.0%, product type
  9.8% / 25.1%, CLIP 4.3% / 14.9%; random 0.9% / 4.6%.
- **C75**: email to the top N, relative lift 10% / 20%: H&M top 5,000 adds 0.40 / 0.81 buyers per launch (1.4% /
  2.7% of its 14-day buyers), 0.10 / 0.21 units in days 1–3 (median 3); replica top 500 adds 0.04 / 0.08 buyers,
  0.03 / 0.05 units in days 1–3 (median 1, 73% of launches sell ≤ 1 unit in 3 days). The 3-day count's noise does
  not move.
- **C76** (`segments.py`, `analysis_segments_villoid.md`): six rule-based segments on the replica (a "family" rule
  held ~0% and was replaced by splitting the occasional customers by recency). Loyal full price 15% of customers,
  38% of revenue, 22% of value at risk, churn 37%; loyal deal-seeking 8% / 15% / 8% / 35%; occasional lapsing
  24% / 16% / 23% / 73%; occasional active 19% / 17% / 23% / 66%; new 17% / 7% / 12% / 84%; one-off 17% / 6% / 12% /
  88%. Model's mean P(churn) per segment within 2 points of the actual rate.

## C77–C79: department forecast, segment playbook

- **C77** (`deptfc.py`, `analysis_deptfc*.md`): weekly units for 299 (replica 292) departments, nine origins every 4
  weeks from 2019-11-14 to 2020-06-25, horizons 1–12. WAPE h 1–4 / 5–12, H&M: seasonal naive (× 8-week ratio) 44.4% /
  57.5%, exponential smoothing (α 0.3) 30.6% / 42.6%, last 4 weeks 30.9% / 42.4%, global LightGBM (Tweedie, lags,
  last year, week of year, horizon, active customers, recent launches) 30.7% / 33.8%. Replica: 53.1% / 58.8%,
  43.1% / 54.2%, 44.2% / 54.5%, 41.3% / 46.3%. Budget-share error over the next 12 weeks: H&M last year's shares
  11.3%, seasonal naive 19.8%, LightGBM 10.1%; replica 14.2% / 16.3% / 12.8%.
- **C78** (`playbook.py`, `analysis_playbook.md`): per 1,000 customers of each replica segment, message at 5% / 10%
  win-back +€301 to +€1,338; €5 voucher at 10% / 20% negative in every segment (break-even 23–41%); holdout per arm
  for a 10% win-back 281–840 (new, one-off, occasional: under one wave) and 2,627–2,847 (loyal: 3–7 waves).
- **C79** REPORT: "Segment playbook" table and "Department demand forecast for open-to-buy".

## C80–C83: prices and markdowns

- **C80** (`elasticity.py`, `analysis_elasticity.md`, `analysis_elasticity_villoid.md`): first sustained cut of
  ≥ 10% per article after ≥ 4 weeks on sale (online), weeks −2..−1 vs +1..+2 against uncut articles of the same
  department, slope of the DiD on log(1 − depth), HC0, DerSimonian–Laird shrinkage. A first version counted the
  cut week as "after" and got −1.91; a cut is only seen in a week with a sale, so that week always holds a unit.
  H&M: 22,448 events, median depth 22%, median 3 units before; pooled −1.36 [−1.39, −1.32]; smoothing +1 −1.27,
  5+ units before −0.86, log1p transform −1.19 (notebook −1.06). 258 departments, τ 0.65; elastic 89 (23 sure),
  inelastic 76 (16 sure). Knitwear −2.3 to −3.5, men's denim trousers −2.47, blouses −2.33; swimwear −0.35,
  lingerie and underwear −0.3 to +0.4, bags −0.24. Price quartiles −1.21 / −1.27 / −1.38 / −1.50. Depth 10–20%
  +0.10, 20–35% −0.72, 35–50% −2.06, 50%+ −1.29. Replica: 8,195 events, median 0 units before; pooled −1.55, but
  −1.32 / +1.99 / −1.13 under the same checks: too thin, its department values are the prior.
- **C81** (`markdown_sim.py`, `analysis_markdown.md`): 18,857 H&M launches Jan–Jul 2020, demand weeks 2–8, equal
  stock per article in a department, price 1, cost 0.40, outlet 0.20. Loser flags (bottom 20% per department):
  own LightGBM on two-day sales + attributes trained on 2018-11-15..2019-10-31 launches (precision 0.33; the early
  loop's dumps are gone), naive 0.29, perfect. Baseline 54.4% of the best gross margin. Department elasticity,
  lasting lift: blanket −1.6 / −2.6 / −3.8 points at 20/30/40% from day 7, −0.6 / −1.0 / −1.5 from day 28;
  targeted (e < −1.5, 36% of launches) −0.1 / −0.2 / −0.5 and +0.0 / +0.0 / −0.1. Depth-adjusted elasticity:
  targeted day 28 −0.33 / −0.25 / +0.31; perfect flags at most +0.99 (blanket, day 7, 40%). Fading lift makes
  early cuts worse.
- **C82** (`pricetest.py`, `analysis_pricetest.md`): half of a department's live articles marked down, ±0.3 at
  90%, true −1.4; φ from week-to-week changes per article (the life-cycle curve is not noise). Comparing arms
  alone never gets there (article spread CV ~1). Pre/post DiD, weeks at 30% / 40% off: replica median department
  (25 live articles, 0.28 units each a week) never, 75th percentile 71 / 34, largest (479 articles) 9 / 4; H&M
  online median 25 / 12, largest 3 / 2. Monte-Carlo at the H&M median, 25 weeks: half-width 0.32. Rule of thumb
  from the formula: weeks ≈ 1,700 φ ÷ weekly units at 30% off, 800 φ ÷ weekly units at 40% off.
- **C83** REPORT: "Prices and markdowns".

## C84–C87: baskets and cross-sell

- **C84** (`basket.py`, `analysis_basket*.md`): basket = customer × day; baskets are contiguous runs in the file,
  repeated articles sit on adjacent lines, line order not sorted by article (2-line baskets ascending 0.506) or
  price, so the first line is probably receipt order. H&M 9.08M baskets, 3.50 lines, €39.8 (online €50.1, store
  €24.4), 67% with 2+ articles holding 87% of value; replica 111k, 4.01 lines, €49.0, 70% / 89%. Department lift
  (support ≥ 0.01% of baskets): outfits and sets on top (men's blazer + trousers 461, sport bottoms + woven 286);
  product groups at chance (upper + lower body 23% of baskets, lift 1.0). First item: cheapest price quarter 75%
  multi-article vs 59% for the dearest; outerwear 38%. P(2+ articles) test ROC-AUC 2020: first item 0.679, past
  baskets 0.652, both 0.731 (replica 0.651 / 0.668 / 0.734).
- **C85** (`crosssell.py`, `analysis_crosssell*.md`): 14-day windows, signals frozen at T; co-purchase over 365
  days (baskets of 2–20 distinct articles), CLIP B/32 (memory-mapped float16 cache), 7/28-day online popularity.
  Candidates: 50 co-purchased, 50 CLIP of another product type, 20 department and 20 overall best sellers
  (second-item recall H&M 0.23–0.28, replica 0.14–0.19). LightGBM lambdarank on bought candidates, trained on H&M
  windows 2019-10-22 / 11-05 / 11-19 (10k baskets each), replica 17 windows 2019-04-09 .. 11-19; tested
  2019-12-03, 2020-02-25, 05-19, 08-11. Second item in top 5: department best sellers 3.9% (replica 2.7%),
  co-purchase 11.5% (7.3%), CLIP alone 0.8% (1.2%), blend 13.0% (9.6%); CLIP inside the blend +0.26 points
  [+0.14, +0.38] (replica +0.51 [+0.16, +0.85]). Cold first items (< 10 baskets in the year): 11% on H&M, 62% on
  the replica. Upside at 2% / 5% slot conversion, one view per online order, all extra: €0.22 / €0.54 per order;
  Villoid €6k / €15k gross margin a year. Order-value A/B needs 0.9M orders per arm; add-to-cart rate 1,000 views.
  A first H&M build was killed at 3.67 GB (41M directed pairs); fixed by counting undirected pairs first.
- **C86** (`newin.py`, `analysis_newin*.md`): launches (first 4 weeks, first sale ≥ 2018-11-15) 18.7% of
  articles bought on H&M, 36.2% on the replica; baskets with a launch 83% multi-article vs 60% (replica 55%).
  Other articles next to a launch: launches 20–24% (H&M), non-launch best sellers 32–33% vs 35–37% without a
  launch. First-week best-seller pairing: mean 44% (replica 27%); top vs bottom third within first-week-units
  deciles +4% weeks 2–8 units (replica +8%); regression +0.191 (s.e. 0.024; replica +0.104, 0.042). Early-winner
  LightGBM with first-two-day basket context: Spearman 0.3238 → 0.3239, top 10% caught 0.239 → 0.239 (replica
  0.1737 → 0.1756, 0.160 → 0.160): no gain.
- **C87** REPORT: "Baskets and cross-sell".

## C88–C91: consolidate and harden

- **C88** `BRIEF.md`: one page for management in the early loop's style: nine headlines (whom to contact, a
  list's worth, the churn model, bidding, payback, segment playbook, department budgets, markdowns as a negative,
  complete the look), six actions, caveats, and a reproduce table (commands and where each number is).
  `run_part.py part ... --dump-tag best` writes the dumps that `economics.py` and `playbook.py` read.
- **C89** (`REPRO.md`): a fresh `git worktree add --detach ~/.cache/hm/repro_churn ee63b2d`, empty `.cache/`,
  every BRIEF command in order. Identical: payback (both), elasticity, markdown policy, price tests (but for a
  blank line), department forecasts (both), new-customer headlines (both), replica churn 0.851836 and RFM
  0.814354, replica lists, replica economics, playbook, cross-sell (both, `diff` empty); H&M churn per date to 4
  decimals. Fixed: (1) the BRIEF's `replica.py lists --out analysis_villoid.md` would have overwritten the
  hand-written C60 summary (now `analysis_villoid_lists.md`); (2) `payback.py` silently drops its bidding table
  unless `newcust.py --extra` ran first (order stated); (3) `analysis_newcust.md`'s sensitivity lines came from
  base and snapshot runs made before C61 changed the postal size (third-decimal moves, file regenerated; the
  profile needs `--profile --extra`); (4) the hand-edited `analysis_pricetest.md` replaced by the script output;
  (5) `economics.py` crashed on H&M (`KeyError: 'y'`): since C72 the 6-month `else` hung on the new
  `if x.eur_per_unit`; fixed, and with the 6-month dumps it regenerates the committed file byte for byte. H&M churn
  0.829674, RFM 0.770122, recency 0.725111, every date identical.
- **C90** (`drift.py`, `analysis_drift.md`): models fitted for each of the six dates (saved with
  `Booster.save_model`), then scored frozen at every later date with features recomputed there (15 pairs; frozen
  scoring rebuilds training rows with 2,000 per cutoff, unused; reload check 0.8202 / 0.8385 identical). Frozen
  minus refit by age 8 / 16 / 24 / 32 / 40 weeks: PR-AUC −0.0018 / −0.0016 / −0.0022 / −0.0015 / −0.0020, 5%
  reach −0.12 / −0.09 / −0.10 / −0.03 / −0.12 points, level error frozen 4.4 / 5.4 / 3.5 / 2.5 / 1.2 vs refit
  3.4 / 3.5 / 3.3 / 4.8 / 3.1 points. By date: at 2020-04-07 every older model −0.0035 to −0.0057; at 2020-06-02
  the February and April models +0.0011 / +0.0003, the 2019 models −0.0031 / −0.0016. No decay with age: the
  drifting statistics live in the features. Cadence: weekly scoring, monthly refit, refit after a shock, level
  from the plan.
- **C91** `MODEL_CARD.md` with `modelcard.py` / `analysis_modelcard.md` (run on the fresh copy's dumps):
  per-date PR-AUC 0.810–0.839 with bootstrap intervals ±0.001, ECE 0.005–0.066, 5% reach 20.4–21.6%, money total
  0.81–1.22 of actual. Slices: mostly-in-store customers 22% of the value at risk but 4.3% of the 5% list (ROC
  0.735 vs 0.788 online); age 25–39 52% of the list vs 42% of the value at risk, under-25 14% vs 21%; ROC by age
  0.756 → 0.799; calibration within 3.5 points in every slice. Monitoring alarm on the lead over RFM (+0.05 to
  +0.09 normally), not raw PR-AUC (±0.015 between dates).

## C92–C95: evidence for the retention case page (`case_data.py`, `case_data.json`, `CASE_OUTLINE.md`)

- **C92** (`analysis_case_c92.md`): 12-month spend to 2020-09-22, 993k customers: top 1 / 5 / 10 / 20 / 50% bring
  11.3 / 31.2 / 45.8 / 64.0 / 89.3% of revenue, Gini 0.61 (replica top 10% 47%, Gini 0.62, mean €164, median €73,
  top 10% €778). Purchase days: 34% one, median 2, mean 4.4; 12+ days = 8% of customers, 33% of revenue. Gaps:
  median 27 days (p10–p90 3–160), by band 91 / 53 / 30 / 12 days. 56-day churn by tenure about 80% under 6
  months, 62% at 6–12, 49% beyond; by frequency 86% (1) → 7% (24+). Return within 56 / 182 days, pre-COVID check:
  36 / 56% (first in 180 days), 56 / 81% (2–3), 83 / 97% (4+); main window (lockdown in the follow-up) 26 / 43 /
  75% at 56 days.
- **C93** (`analysis_case_c93.md`, T = 2019-09-24): top 10% (44% of revenue) 14 purchase days, 6.1 items a day,
  84% online, 28 departments, first order 10.9 items; lapsed (35% of active) 2 days, 70% online, 3 departments,
  73% acquired in the data, first order 3.9 items, 30% all-markdown. Same age and department mix. Established
  lapsers' last 90 days at 0.75× their earlier purchase rate (others 0.92–0.94×). Weekly curve, lapsed vs
  retained matched on spend decile × days band: last 8 weeks vs weeks 26–9 0.59× vs 0.90× (top 20%: 0.58× vs
  0.75×); no purchase in the last 8 weeks 69% vs 56%. A first version's "established" filter (first purchase a
  year before T) kept only the data's first four days; replaced by "buying before 2018-12-20".
- **C94** (`analysis_case_c94.md`): 56-day return rate, six dates: club ACTIVE 40.8% (standardised to the
  frequency mix 40.2%), PRE-CREATE 11.4% (24.9%), LEFT CLUB 17.3%; the ACTIVE gap +22 to +32 points with no trend
  toward the snapshot; LEFT CLUB buyers (466) last bought a median 344 days before the end (75% before March
  2020). Newsletter Regularly 45.9% vs NONE 36.3% (standardised 42.1% vs 38.5%, +3 to +4 points in every band).
  Pre-COVID weekly return rate vs discount share: correlation +0.35, top vs bottom quarter 1.10×. Model gain:
  recency / frequency / spend 56%, BG/NBD 29%, features at least partly shaped by H&M about 10% (flags 2.5%).
- **C95** `CASE_OUTLINE.md`: nine sections with claims, numbers and data keys.

## C96–C100: the operating view

- **C96** `retention_pipeline.py` + `RETENTION_PIPELINE.md` (replica, waves 2020-06-30 / 07-07 / 07-14): fit ~23 s,
  11.8k active, 5% list 592, 10% sha256-hashed persistent holdout (70 / 64 / 68), list share of expected lost
  value 21.4% / 12.9% / 10.2% under a 28-day cap; A/A readout holdout minus treated +6.4 / +2.4 / +5.2 points (s.e.
  ~6); predicted base churn 65% vs realised 71–72%. Bugs found and fixed: the cap first covered only the treated,
  so the holdout re-entered (21% of the next list, expected-lost-value SMD −0.68); segment names with commas were
  unquoted in the CSV. Lists with ids go to `.cache/pipeline_run/` (git-ignored).
- **C97** `CASE_OUTLINE.md` §10 "What operating it needs": engagement, consent and caps, campaign and incentive
  cost, uplift history, ROAS / CAC by channel, returns, service contacts, CRM loop; had / needed / why.
- **C98** `bidding.py` + `BIDDING_SPEC.md`: calibrated (20 bins) E[6-month value]: day 0 vs day 7, constant CPA H&M
  1.44× → 1.51×, replica 1.58× → 1.68×; diminishing returns 1.19× → 1.22×, 1.26× → 1.29×; perfect foresight
  2.98× / 3.00× (1.71× / 1.73×). Rank correlation day 0 0.698 / day 7 0.733 (replica 0.751 / 0.782); 8.2% buy again
  within 7 days. A p95 cap on calibrated values costs value (H&M day 7 1.51× → 1.37×), p99 changes nothing.
- **C99** `measure.py` + `MEASUREMENT_PLAN.md`: weeks to detect a lift in the 56-day return rate, whole segments
  every 4 weeks: 2 points 48–227 weeks (10% holdout) / 17–82 (50-50); 5 points 8–36 / 3–13; value list 2 points 88
  / 32 weeks, 5 points 14 / 5. Monthly report template.
- **C100** `CASE_OUTLINE.md` §11 "From research to operations".

## C101–C103: what better data and methods would add (simulations, replica)

- **C101** (`engagement.py`, `analysis_engagement.md`): `churn_train.build` patched to append a synthetic
  engagement score r z(ret) + sqrt(1 - r^2) e (training rows with their own outcomes, the test date with the test
  outcome), model refitted on six dates; r = 0 reproduces the replica model (0.8529 ...). PR-AUC 0.852 / 0.866 /
  0.904 / 0.949 at r 0 / 0.2 / 0.4 / 0.6; 5% reach 20.5 / 21.6 / 23.3 / 26.6%; message at 10% win-back +€3.7k /
  3.9k / 4.3k / 4.9k per 1,000; €5 voucher break-even 6.0 / 5.2 / 3.9 / 2.2%.
- **C102** (`uplift.py`, `analysis_uplift.md`): tau = a g(q) u, mean 3 points, u lognormal (sd 0.5), shapes
  mid-risk 4q(1-q), risk q, sleeping dogs 4q(1-q) - 0.6(1-q)^3 (2% negative); 10% lists, 10 seeds x 6 dates. Per
  1,000 contacts: P(churn) €67 / 226 / 73, expected lost value €2,095 / 1,363 / 1,968, best on (q, v) €2,421 /
  1,363 / 2,173, oracle €2,717 / 1,572 / 2,441. Learning with whole-base 50/50 waves: quadratic model beats ELV
  after 1 wave (mid-risk), half the gap after 4 (sleeping dogs); 30-cell model ~8 waves (mid-risk), never within 64
  (sleeping dogs).
- **C103** `CASE_OUTLINE.md` §12 "What better data and methods would add".

## C104–C107: how much the Villoid figures depend on the 2% sample

- **C104** `make_replicas.py <out dir> <salt>`: the same multiplicative hash as `make_villoid_replica.py`
  (h = cid × 2654435761 mod 2^32), online purchases only; salt s keeps the s-th 2% slice of hash space, so the five
  samples are disjoint. Salt 0 rebuilt the original replica byte for byte (445,417 transactions).

  | sample | path | transactions | customers |
  |---|---|---|---|
  | 0 (the replica used so far) | `~/.cache/hm_villoid` | 445,417 | 22,252 |
  | 1 | `~/.cache/hm_villoid_s1` | 440,994 | 22,188 |
  | 2 | `~/.cache/hm_villoid_s2` | 454,489 | 22,118 |
  | 3 | `~/.cache/hm_villoid_s3` | 453,227 | 22,200 |
  | 4 | `~/.cache/hm_villoid_s4` | 449,365 | 22,155 |

- **C106, for the early-winner loop:** the four extra replicas are ready at the paths above, same folder layout
  as `~/.cache/hm_villoid` (`transactions.parquet` filtered, `articles.parquet` and `customers.parquet` copied).
  Its margin figures (E69, E75 villoid_eval / plan_sim) can be re-run with `--data ~/.cache/hm_villoid_s<n>`; this
  loop has not run that code.
- **C105** `replica_sweep.py run <salt>` (one sample per call, ~4 min, results in `.cache/replica_sweep/`) and
  `replica_sweep.py report` (`analysis_replica_sweep.md`, case_data [c105]). The churn model is refitted on each
  sample; `crosssell.py`, `engagement.py` and `uplift.py` take `--sample <n>`. Mean (min – max) over the five:
  - model PR-AUC 0.851 (0.849–0.852), RFM 0.813 (0.810–0.816), lead +0.038 (+0.036 to +0.042);
  - 5% / 10% lists reach 20.4% (20.3–20.6%) / 32.8% (32.4–33.0%) of the value at risk;
  - a message at a 10% win-back earns €3,741 (€3,684–3,795) per 1,000 contacts; the €5 voucher breaks even at
    6.1% (5.9–6.2%); segment break-evens 23–41% on every sample, each segment within 1–6 points;
  - 12-month spend: mean €164 (161–166), median €73 (72–74), top 10% €781 (755–802), top-10% share 47.5%
    (46.8–48.5%);
  - payback at 400 NOK: 2019 Q1 cohort month 2–3 (margin 867–930 NOK), Q3 month 4–6 (593–668 NOK);
  - bidding lift day 0 1.57× (1.51–1.63), day 7 1.65× (1.59–1.71), with diminishing returns 1.28× (1.26–1.29);
  - simulated engagement (r = 0.4): +0.051 PR-AUC (+0.049 to +0.053), +€507 (+€411 to +€552) per 1,000,
    break-even 4.0% (3.8–4.2%);
  - simulated uplift, gap from today's list to the best risk-and-value model: mid-risk €317 (304–339), sleeping
    dogs €206 (194–221) per 1,000;
  - cross-sell slot: second item in the top 5, blend 9.3% (9.1–9.6%) vs department best sellers 2.8%
    (2.5–3.1%); margin a year €6.3k (6.0–6.5k) at 2%, €15.6k (15.0–16.3k) at 5%.
  Conclusion: the replica's money figures move 3–8% between samples, the rankings and the conclusions not at all.
  The least stable: payback (±1 month), the engagement gain (28%), the department-best-seller hit rate (21%).
- **C107** `CASE_OUTLINE.md`: a "five samples: …" range after each replica money figure, "one sample" where a
  figure was not re-run, and a note in the header.

## C108–C111: customer value per product (`prodcust.py`, `PRODUCT_CUSTOMER_LINK.md`)

- **Value model.** C50 extended to every buyer: basket, history before the day, age. It is rolling, retrained
  every 28 days from 2019-06-01 on purchases whose 6-month outcome had ended; Spearman with realised 0.64–0.68.
  - The data's short history makes early "new" customers impure: their realised 6-month value is 0.21 units in
    Nov 2018 against a stable 0.08–0.09 from Jun 2019 (`prodcust.py levels`), and the raw model over-predicts
    1.2–2.3×.
  - So each class is rescaled to its realised level over the period, the one aggregate look-ahead. 12 months =
    6 months × 1.89 / 1.84.
- **C108** (full H&M, 37,796 launches from Jun 2019 to Jul 2020):
  - New customers are 8.4% of weeks 0–8 buyers (median launch 7.7%; 10th–90th percentile 3.9–13.2%).
  - Their forward value is 0.123 units at 6 months and 0.234 at 12; all early buyers 0.654 at 6 months.
  - Predicted value of early buyers: 0.646 (new 0.121).
  - The launch-level value index is noise: split-half reliability 0.23. The predicted index has reliability 0.67
    and Spearman 0.41 with realised; quintiles 1.03–1.85 realise 1.04–1.61.
  - Best new customers come with full body (1.57), shoes (1.50), lower body (1.42) and ladieswear (1.38). Worst:
    socks and tights (0.93), accessories (1.14) and hoodies.
- **C109** (top 10% per department × 13-week period, 473 groups):

  | ranking | overlap with (i) | units | margin | buyer value |
  |---|---|---|---|---|
  | (ii) units × buyer value | 78% | −2.3% | | +2.4% |
  | (iii) margin + new-customer value | 68% | | +8.1% | |

  - (iii) overlaps margin alone by 91%; new-customer value is 11.7% of (iii).
  - Moving up: higher price bands (top fifth 11% → 13% (ii) / 30% (iii)), dresses and skirts; swimsuits and
    hoodies in (iii). Moving down: T-shirts, necklaces, socks.
  - Per unit, new-customer margin is 11–23% of the unit margin by product group.
- **C110** (replica, day-28 reorders of the top 10%; the reorder brings weeks 5–8 sales; incremental = margin +
  new customers' 12-month margin). Change against (i), NOK a year:

  | rule | five samples, mean (min–max) | realised new-customer value | full H&M |
  |---|---|---|---|
  | (ii) | −41.7k (−47.2k to −35.2k) | −16.3k | −2.3% |
  | (iii) | +19.4k (+14.2k to +30.3k) | +10.5k | +6.1% |
  | margin alone | +25.5k (+14.7k to +32.6k) | | +6.9% |

  The reorders under (i) carry 429k NOK a year.
- **C111:** `PRODUCT_CUSTOMER_LINK.md`, `product_value_per_unit.csv` (product group × price band), `CASE_OUTLINE.md`
  section 13, and `case_data.json` key `c108_c110`.

## C112–C114: annualised lists, a premium base, second-purchase timing (results also in `results_bets.tsv`)

- **C112** (`annual.py`, `analysis_annual.md`, five replica samples). The churn model was refitted at 52 weekly
  dates (2019-08-06 .. 2020-07-28), and the cadences replayed with the pipeline's rules (both arms capped, a
  persistent 10% hashed holdout). Value at risk is counted once per customer-day.

  | cadence | contacts a year | distinct | overlap in the naive sum | per 1,000 | margin a year at 10% (share of revenue) |
  |---|---|---|---|---|---|
  | (a) 5% every 4 weeks, 28-day cap | 6,281 | 2,614 | 0% | €62.2k | €19.5k (0.74%) |
  | 5% every 4 weeks, no cap | 6,277 | 1,755 | 25% | €57.2k | €17.9k (0.68%) |
  | (b) 5% every 8 weeks | 3,150 | 1,574 | 0% | €76.2k | €12.0k (0.46%) |
  | (c) 1.25% weekly, 28-day cap | 6,314 | 1,936 | 16% | €60.8k | €19.2k (0.73%) |

  - An isolated wave reaches €75.9k per 1,000.
  - "7,000 contacts × €3.7k" (€26.2k) overstates the year by 34%. It counts the holdout as contacts, and the cap
    forces alternate waves down the ranking.
  - The cap itself prevents double counting and reaches more than no cap.
  - Per year, (a) brings 0.37% / 0.74% / 1.48% of online revenue (€2.64M) at 5 / 10 / 20% win-back.

- **C113** (`premium.py`, `analysis_premium.md`). Two premium replicas drawn from H&M's 1.1M online customers
  (22,252 customers, online purchases only), weighted by basket and by the median gap between purchase days; the
  share of one-purchase-day customers held at 37.6%.

  | | replica | premium (basket ×1.5, gap ×1.6) | strong (×2, ×2.5) |
  |---|---|---|---|
  | mean basket / purchase days in 2 years / median repeat gap | €49 / 5.0 / 56 d | €68 / 3.9 / 104 d | €84 / 2.8 / 194 d |
  | 56-day churn | 67.7% | 73.6% | 82.0% |
  | 5% list reach, model / BG/NBD × spend | 20.5% / 20.5% | 20.9% / 20.9% | 21.5% / 21.4% |
  | value at risk per 1,000 contacts / message at 10% | €74.8k / €3.7k | €100.5k / €5.0k | €120.7k / €6.0k |
  | voucher break-even, €5 / 10% of basket | 6.0% / 5.9% (€4.91) | 3.3% / 4.7% (€6.85) | 1.9% / 3.4% (€8.42) |
  | segment break-evens, 10% voucher | 22–40% | 20–41% | 12–41% |

  - The ranking does not move, and BG/NBD × spend still equals the model.
  - Money per contact rises with the basket; voucher break-evens fall.
  - One-off customers grow from 17% to 34% of the active base, loyal from 23% to 7%.
  - With 104–194-day gaps, the 56-day window mostly measures the normal gap.
  - On a 6-month horizon (`premium.py eval6`, horizon6m.py's task, four dates):
    - churn is 41.9% / 45.0% / 53.5%;
    - the 5% list reaches 20.0% / 21.7% / 23.0%, and BG/NBD × spend 20.3% / 22.7% / 23.7%;
    - the 10%-of-basket voucher breaks even at 4.2% / 3.2% / 2.3%.

    A premium base should be scored on 6 months, and BG/NBD × spend is enough.
- **C114** (`nudge.py`, `analysis_nudge.md`, five replica samples and full H&M). New customers waiting at day k:

  | day | 7 | 14 | 28 | 42 | 56 | 70 | 84 |
  |---|---|---|---|---|---|---|---|
  | P(buy in next 56 days) | 20.5% | 18.8% | 17.3% | 16.3% | 15.2% | 14.1% | 13.1% |
  | value at risk per contact | €92 | €97 | €99 | €99 | €100 | €97 | €94 |

  - The curve is a plateau from day 14 to day 70 (within 3%, inside the sample spread); full H&M is the same shape
    at €81–84.
  - Day 14 reaches the most value in total: 8,466 contacts a year, €822k at risk, €41k message margin at 10%.
  - A €5 voucher breaks even at a 2.1% (day 14) to 1.6% (day 70) win-back, against 6.0% on the churn list, if a
    won-back new customer is worth as much as an unprompted returner.

## C115–C117: one money table, second-purchase content, nudge test length

- **C115** (`case_numbers.py` → `CASE_NUMBERS.md`; `annual.py combined`; a 10% cadence added to `annual.py`).
  Every retention euro figure is listed with its five-sample range and source run.
  - The combined programme (4-weekly 5% list + day-14 nudge; 184 customers a year on both, counted once) brings
    €33.9k a year at 10% (€33.0k–34.5k): 0.64% / 1.29% / 2.57% of revenue at 5 / 10 / 20%. With the nudge
    valued over 6 months it is €47.1k (1.79%).
  - The nudge alone in the C112 year: 5,760 contacts after the holdout, €14.3k (56 days) or €27.6k (6 months)
    at 10%.
  - Recomputed on C112 contact counts and depth (0.82 for the 5% list, 0.79 for the 10% list):
    - moderate engagement €2.6k a year (was €3.5k), strong €5.6k (was €8k);
    - uplift mid-risk €3.2k (was €4.6k), sleeping dogs €2.0k;
    - the 10% list sends 12,562 contacts a year, not 14,000.
  - CASE_OUTLINE §12 and §14 corrected. REPORT.md and BRIEF.md agree.
- **C116** (`secondbasket.py`, `analysis_secondbasket.md`, five samples, 10,543 returners in days 15–70, email on
  day 14).

  | candidates | MAP@12 | hit rate |
  |---|---|---|
  | 4 first-order articles + 4 style variants + 4 department best sellers | 0.0335 | 10.9% |
  | first order alone | 0.0313 | |
  | style variants | 0.0152 | |
  | department best sellers | 0.0111 | |
  | new arrivals | 0.0075 | |
  | global best sellers | 0.0039 | |
  | bought together | 0.0034 | |
  | CLIP-similar | 0.0027 | |

  - 36% of second-basket items were not sold in the 91 days before the email.
- **C117** (`nudge.py power`, `analysis_nudge_power.md`). 596 new customers a month on the replica, 121 a week
  still waiting at day 14; natural rate 17.6% over 56 days, 38.5% over 6 months.

  | lift | weeks to enrol at 50/50, 56 days | 6 months | with a 10% holdout |
  |---|---|---|---|
  | +3 points | 45 | 69 | about 2.8× longer |
  | +5 points | 17 | 25 | |
  | +10 points | 4 | 6 | |

  - Premium base on 6 months: a 5-point lift needs 24 weeks of enrolment and reads out after 50 weeks.

## C118–C120: contact cost, returns, email content on a premium base (all in `CASE_NUMBERS.md` §9–11)

- **C118** (`annual.py channels`, `analysis_channels.md`). Assumed costs per contact: push €0, email €0.002, SMS
  €0.05 / €0.10, paid social €0.50 / €1 / €2. Each 4-weekly wave lists everyone whose expected lost value × w × 50%
  exceeds the cost; win-back is assumed flat over depth.

  | channel | list per wave (share of active) at 10% | margin a year at 10% (share of revenue) |
  |---|---|---|
  | email | 54% | €63.6k (2.41%) |
  | SMS €0.10 | 53% | €57.6k (2.19%) |
  | paid social €1 | 17% | €27.7k (1.05%) |
  | paid social €2 | 6% | €10.2k (0.39%) |

  - Email and push are capped by the 28-day rule, not by cost.
  - The nudge is worth €1.26 / 2.51 / 5.02 per contact at 5 / 10 / 20%; on the cheap channels the deep list
    already holds nearly every nudge contact.
- **C119** (`annual.py returns`, `analysis_returns.md`; assumed rates).

  | returns | €5 voucher break-even | programme at 10% a year |
  |---|---|---|
  | none | 6.1% | €33.9k |
  | flat 25% | 8.4% | €25.4k |
  | flat 35% | 9.9% | €22.0k |
  | flat 50% | 13.4% | €16.9k |
  | variable (basket size and repeated product types, mean 35%) | 13.3% | €20.1k |

  - Under the variable rate, 5% list reach falls from 20.3% to 16.0% (16.4% if ranked on net value); the
    programme brings 1.17% of net revenue, against 1.29% for any flat rate.
- **C120** (`secondbasket.py --data villoid_premium / villoid_premium2`). The same content wins on the premium
  bases: first order + colours + department best sellers, MAP@12 0.028 / 0.025, hit 11.5% / 10.7% (replica
  0.034 / 10.9%).

## C121–C123: consent, unsubscribes, the decision memo (`CASE_NUMBERS.md` §12–14, `RETENTION_MEMO.md`)

- **C121** (`annual.py consent`, `analysis_consent.md`; the newsletter flag as a consent proxy, 35% returns).
  - 38% of the active base carries the flag; the unflagged hold 64% of the value at risk (68% of the 5% list's).
  - Margin a year at 5 / 10 / 20% win-back:

    | reach | margin a year | share of net revenue at 10% |
    |---|---|---|
    | email to flagged only | €7.4k / €14.8k / €29.6k | 0.86% |
    | + paid social at €1 for the rest | €8.0k / €22.5k / €59.7k | 1.31% |
    | + paid social at €2 for the rest | €7.5k / €16.1k / €45.0k | |

  - If everyone could be emailed, about €41k at 10% net of returns.
- **C122** (`annual.py fatigue`; assumed unsubscribe 0.1 / 0.3 / 0.5% per email, consented customers, 35% returns).
  - The best plan at every rate is weekly with the 28-day cap, as deep as allowed: €18.5k / 18.4k / 18.3k /
    18.2k a year at 10%.
  - 0.5% costs 1.9% of the margin; 3.4% of those contacted unsubscribe.
  - The 4-weekly cap-limited list earns €14.7k, the 4-weekly 5% list €4.4k.
  - Response decay with frequency is not modelled; it, not unsubscribes, sets the real depth.
- **C123** `RETENTION_MEMO.md`: one page for Villoid, all figures cited from CASE_NUMBERS.md.
  - Headline: €15–23k a year at a 10% win-back (0.9–1.3% of net revenue).
  - 90-day plan: data logging; both emails launched in week 2 with 50/50 tests; weekly vs 4-weekly test; paid
    social held until a win-back is measured.
  - Readouts: 5 weeks on the list for +5 points; week 12 / 25 for the nudge at +10 / +5 points.

## C124–C126: the dormant base, a premium-shaped programme, the page figures (`CASE_NUMBERS.md` §15–16)

- **C124** (`dormant.py`, `analysis_dormant.md`, five samples, four quarterly dates).
  - **Size and value:** dormant 6–12 months is 4,413 customers (active 10,698) and brought 11.3% of last year's
    revenue. The 1–2-year group, truncated, reaches 3,958 at the last date.
  - **Unprompted return:** 11.7% within 56 days and 28.4% within 6 months (1–2 years: 6.3% in 56 days).
  - **Ranking (AP, base 0.101):**

    | ranker | AP |
    |---|---|
    | frequency | 0.154 |
    | refitted model | 0.151 |
    | recency | 0.132 |
    | BG/NBD | 0.082 (below random) |

  - **Money:** a quarterly email to the top 10%, net of 35% returns, is worth €52.8k at risk per 1,000, message
    €2.6k at 10%, €5 voucher break-even 3.9%. A year: €3.0k / 6.0k / 11.9k at 5 / 10 / 20% (0.17 / 0.35 / 0.70% of
    net revenue); 32% of the list carries the newsletter flag.
  - It does not change the memo's first 90 days; added there as a later test.
- **C125** (`annual6.py`, `analysis_programme6.md`; 6-month scoring at seven 4-weekly dates, Sep 2019 – Mar 2020
  annualised, 35% returns, one sample per base). Programme at 10%:

  | base | margin a year | share of net revenue |
  |---|---|---|
  | standard | €24.5k | 1.43% |
  | premium | €32.9k | 1.82% |
  | strong premium | €39.0k | 2.50% |

  - Ranges at 5–20%: 0.71–2.86% (standard), 0.91–5.00% (premium-shaped).
- **C126**: every one of the memo's 26 figures checked against CASE_NUMBERS.md (23 direct, 3 differences of cited
  rows, 1 mechanism). `PAGE_FIGURES.md` lists 26 headline figures with their CASE_NUMBERS row and the run behind
  them. The memo gained a dormant line (§15) and the premium range (§16).

## C127–C129: the simple model, the calendar, an early second purchase (`CASE_NUMBERS.md` §17–19)

- **C127** (`annual.py bgonly`, `analysis_bgonly.md`; five samples, cadence (a), nudge, 35% returns).
  BG/NBD × trailing spend, refitted monthly, brings €22.1k a year at 10% against €22.0k for the full model (+0.2%,
  −0.5% to +0.8% per sample), both 1.29% of net revenue, with the same 20.3% one-wave reach.
  - Operating cost: 0.25 s per refit and the purchase log alone (4 numbers per customer), against 44 s and 74
    features for the full model.
  - Start with BG/NBD.
- **C128** (`annual.py timing`, `analysis_timing_year.md`).
  - One wave's net value at risk per 1,000 is €56.2k in Dec 2019 and €42.6k in May 2020; sale-heavy 8-week
    windows reach €52.3k against €49.2k (correlation +0.36).
  - 13 waves of 5% at 10%: even €12.8k (offset ±1%), the best 13 weeks with hindsight €12.9k (+1.1%), picked by
    predicted value €12.2k (−4.5%: bunched waves plus the cap). Keep the even rhythm.
  - Season, sale and lockdown cannot be separated.
- **C129** (`nudge.py early`, `analysis_early_second.md`; association only). Among new customers waiting at day 14,
  those who buy again in days 15–70 (20%) spend €159 in the next 12 months against €68 matched (gap €84–99; full
  H&M €147 vs €57). 22% vs 50% buy nothing that year.
  - That is a ceiling of about €91 (€59 net of returns) beyond the nudge's 56-day value.
- Memo: the simple model, the even rhythm and the C129 ceiling added; PAGE_FIGURES rows 27–29.

## C130–C132: back to research (`CASE_NUMBERS.md` §20–22; all three in `results_bets.tsv`)

- **C130** (`lifetime.py`, `analysis_lifetime.md`; the C112 year on five samples, cadence (a), nudge, 35% returns).
  Stronger classic models in BG/NBD's slot. Keep rule: beat BG/NBD on every sample by more than its own range
  across samples (€881 at 10%).
  - PR-AUC: BG/NBD 0.835, Pareto/NBD 0.840 (better at every date), BG/NBD per tenure band 0.839, per
    first-basket band 0.837, 12-month fit 0.829.
  - Money at 10% against BG/NBD: €−10, €+58, €+12, €−19 a year on average. Gamma-Gamma spend in place of trailing
    spend loses reach (18.2% against 20.3%, €−873).
  - None kept: the list's money is set by trailing spend, not by how lapsing is modelled.
- **C131** (`nowcast.py`, `analysis_nowcast.md`; full H&M, 41 weekly cutoffs Oct 2019 – Jul 2020). Level error in
  points.
  - Before the window: persistence 4.0, a market ridge (fresh share, momentum, online share, weeks since a sale)
    3.5, with sales against a year earlier 7.9. At the six test dates the raw model misses by 3.3, the market
    nowcast by 3.2.
  - In the window: buying in the first 7 days alone 3.0; with the market signals 3.5; ratio methods 6–8.
  - Same weeks last year: 2.7 over the 20 weeks of 2020 where it exists (persistence 5.4 on those weeks).
  - For a budget: last year's level, revised after the first week, with a ±3–4-point band.
- **C132** (`seqmodel.py`, `analysis_seqmodel.md`). A GRU (hidden 32, MPS) over 52 weeks × 6 signals, as a score
  next to the gradient-boosted model, with logit blends at 0.25 and 0.5.
  - Screen, 2 dates × 2 seeds: the 0.25 blend lifts loyal PR-AUC by 0.004 and overall by 0.0006 (passes).
  - Full H&M, 6 dates: the GRU alone is below the GBM everywhere (overall −0.009 to −0.020). The 0.25 blend lifts
    loyal PR-AUC at 5 of 6 dates (+0.0014) but lowers overall at 4 of 6. Not kept.
  - The loyal stoppers stay at PR-AUC 0.24–0.35 within the segment, as with C16's sequence features.

## C133–C135: a borrowed model, reproducibility, who the list contacts (`CASE_NUMBERS.md` §23–25)

- **C133** (`borrow.py`, `analysis_borrow.md`; the 13 wave dates of the C112 year, five samples, cadence (a) +
  nudge, 35% returns). The full churn model fitted on full H&M (stores and online, 717k active a date) at each
  wave date and applied as is to the replica, features from the replica's own log.
  - PR-AUC 0.855 against the replica's own model's 0.848 (+0.0068, every sample, beyond the own model's 0.0035
    spread); reach 20.8% against 20.3%; level error 3.6 points raw, 3.3 shifted to the replica's last-cutoff
    churn, against 4.0.
  - Money at 10%: +€231 a year (+1%; +€145 to +€393, every sample) against a €968 range across samples. The
    50/50 blend adds nothing over the borrowed model alone.
  - BG/NBD with H&M's parameters: PR-AUC 0.832 against the replica's own BG/NBD 0.835, level off by 7.0 points.
  - An upper bound (same retailer). Take a bigger business's model for ranking if one is on offer; the money and
    the simple-model advice do not change.
- **C134** (`repro_case.py`, `REPRO_CASE.md`). A fresh `git worktree add --detach` of ed318ac at
  `~/.cache/hm/repro_churn/c134-ed318ac`, empty `.cache/`, the main checkout's `.venv`. Re-run steps:
  - the six full-H&M windows (`run_part.py`);
  - the five-sample replica sweep;
  - all 260 weekly C112 refits, then simulate, combined and bgonly.
  - All 17 headline numbers are exact (PR-AUC 0.829674 and 0.851836, reach 20.87% and 20.48%, €3,738 / €3,741
    per 1,000, the C112 cadence table, C115's €33.9k / €47.1k, C127's €22.0k / €22.1k), and every stored number
    behind them is bit-identical (largest difference in any prediction 0). No crash and no order dependency, unlike
    C89's five mismatches.

- **C135** (`listmix.py`, `analysis_listmix.md`; aggregates only). The value list's make-up against the active base
  (ratio = share of the list / share of the base; flag beyond 2× either way).
  - Replica, the C112 year's lists, five samples: 25–39-year-olds 1.36×, customers with 52+ weeks of tenure 1.27×;
    under-25s 0.57×, over-60s 0.61×, new customers (< 13 weeks) 0.52×; postal-code size 1.00–1.12×; the
    placeholder code 0.36× (flagged).
  - Full H&M, the 5% list at six dates: the same pattern, plus store-only shoppers 0.08× (1.9% of the list, 24%
    of the base, 14% of the value at risk) and mostly-store 0.28× (flagged); online-only 1.40×.
  - None over-contacted by more than 2×. The skew follows the value at risk except by channel and for the
    placeholder code. MODEL_CARD gained a responsible-use note.

## C136–C138: one model on lost value, action per customer, the v3 summary (`CASE_NUMBERS.md` §26–27)

- **C136** (`direct.py`, `analysis_direct.md`; six H&M dates, five replica samples at the 13 C112 wave dates).
  Three one-model forms, each on the churn model's features and training cutoffs:
  - a Tweedie model on lost value (1[churn] × trailing spend × 56/180);
  - a Tweedie model on realised shortfall;
  - a spend-weighted classifier × spend.
  - 5% list reach against the product form's 20.87% (H&M) and 20.34% (replica, range 0.62): −0.34 / −0.87,
    −3.05 / −2.27, −0.10 / −0.52 points; every replica sample lower; money at 10% €−437, €−828, €−127 a year.
  - Not kept. The product is already the zero-inflated form with the magnitude (trailing spend) known at T.
- **C137** (`policy.py`, `analysis_policy.md`; SIMULATION on C102's shapes, mean message uplift 3 points, a €5
  voucher doubling it and paid by every buyer, email €0.002 to the flagged only, paid social €1, 35% returns, the
  C112 year's 13 waves). 50-cell tables (risk × value quintiles × flag). Year's margin, mid-risk / risk / sleeping
  dogs:
  - emailing the 5% list: €3.4k / €1.9k / €3.0k;
  - emailing every flagged customer: €10.8k / €6.5k / €8.4k;
  - a table on the case's assumption: €10.6k / €6.5k / €8.3k (€−224 / €+43 / €−190 against emailing everyone);
  - a table with known uplift: €12.5k / €6.5k / €9.4k (+15% / 0 / +11%, nearly all paid social to unflagged
    high-value customers in the bands that respond).
  - Vouchers never move the year (also at 3× effect). Depth is most of the gain; action choice needs uplift first.
- **C138** (`V3_SUMMARY.md`): one page on v3 covering what was kept, what surprised, what held across samples and
  in the reproduction, and the next three data sources. The sources: randomised contact outcomes, returns per
  order, and browsing and service contacts. Every number is cited to CASE_NUMBERS or REPORT.

## C139–C141: fresh dates never used in development (`fresh.py`, `CASE_NUMBERS.md` §28)

- **Dates:** 2019-11-22, 2020-01-17, 2020-03-13, 2020-05-08.
  - The suggested Tuesdays (11-19, 01-14, 03-10, 05-05) were all used before, in the C112 weeks, cross-sell,
    dormant and timing work. Every earlier grid is on Tuesdays or Thursdays, so these Fridays are new.
  - Training cutoffs at T − 56k, so only outcomes known before T. Nothing tuned on them.
  - The rebuilt final model matches the harness to 3e-08 (replica sample 0, 2019-10-22).
- **C139** (`analysis_fresh.md`). Full H&M:
  - PR-AUC 0.824 (six dates 0.830); RFM 0.769 (0.770), BG/NBD 0.801 (0.803), recency 0.724 (0.725).
  - Lead +0.055 (+0.036 at 2020-03-13, the lockdown window, to +0.076), every paired interval ±0.001 and above
    0; six dates +0.060. Reach 20.7% (20.9%).
  - Replica: model 0.839–0.842 (0.849–0.852), lead +0.039 to +0.046 (+0.036 to +0.042), every date's interval
    above 0. The lead holds; about a tenth of the H&M edge does not carry over.
- **C140** (32 H&M and 160 replica ablation fits). Each step's gain on the fresh dates, against its logged gain:
  - neighbours +0.0037 (+0.0030), 4/4 dates up;
  - attributes +0.0024 (+0.0034), 4/4;
  - lifetime model +0.0004 (+0.0072) and mix +0.0004 (+0.0019): overlap with later features;
  - co-buyers +0.0003 (+0.0006);
  - same season −0.0002 (+0.0009), DART −0.0005 (+0.0008) and market −0.0005 (+0.0008), each up on 1/4 dates.
  - The last three are noise. They passed the 0.0005 bar narrowly, like the early-winner loop's change. DART is
    +0.0063 on the replica (20/20). The model is not changed.
- **C141** (`analysis_fresh_level.md`; C131's nowcasts on a Friday-anchored series). Mean absolute level error in
  points:
  - raw model 5.0 (six dates 3.3): +0.8, −1.2, −11.0, +7.0, i.e. budget +0.4%, −2.7%, −21.7%, +18.0%;
  - market 3.3, first week 3.6, last observed 5.9, last year 1.3 (one date only).
  - The ±3–4-point band fails at the two COVID-window dates. Replica raw model −0.5 on average (−5.3 to +6.3),
    budget ±12%.
- **Flags:** V3_SUMMARY's kept-step list now says that same season, DART and market state did not hold on fresh
  dates, and MODEL_CARD widens the budget band in shocks. The case's euro figures do not change: they rest on
  ranking, which held, with reach 20.7% against 20.9%.

## C142–C144: a pre-registered simplification, budget scenarios, the keep rule (`CASE_NUMBERS.md` §29)

- **C142** (`PREREG_C142.md` committed in 39efa38 before any run; `simplify.py`, `analysis_simplify.md`).
  - The candidate: the final model without same season, market state and DART. Judged on the six test dates, seeds
    0 and 1.
  - Checks: the seed-0 rebuild is identical to the C35 dumps, and the seed-1 refit reproduces the logged PR-AUC at
    all six dates.
  - Loss +0.0019 PR-AUC (+0.0010 to +0.0048 per date, the largest at the reopening); 0 of 6 dates within 0.0005;
    reach −0.09 points.
  - Not accepted, so no fresh-date confirmation, and the default stays.
  - The three steps are worth +0.0019 on the dates they were chosen on and about 0 on the fresh dates: somewhere
    between 0 and +0.002.
  - Classifier fit 173 s against 27 s; 74 against 67 features. Replica fresh dates: −0.0064 without DART (20/20).
- **C143** (`budget.py`, `BUDGET_SCENARIOS.md`; five samples, the C112 year's waves, the list picked by the plan,
  the true level a logit shift of ±5 / ±10 points).
  - Value at risk per window −21% / −11% / +12% / +24% (€100k–€156k against €126k).
  - The 5% list's margin at 10%: €9.8k to €16.1k against €12.7k.
  - Customers a €1 contact pays for: 1,029–2,437 against 1,678.
  - Re-plan when the first-week nowcast is more than 3 points from the market-nowcast plan: fires 7 of 41 weeks,
    error 3.5 → 3.0, catches 4 of 12 misses over 5 points. It never fires on the four fresh dates, the lockdown
    included. So: budget a range.
- **C144** (`keeprule.py`, `analysis_keeprule.md`, `program.md`). The early-winner loop's E131 rule, translated to
  six windows, replayed on 10 kept steps:
  - rules 1–3 reject none, though rule 1 was unchecked for 6 of them (no seed-1 logs);
  - rule 4 rejects C19b's article part (+0.0001);
  - rule 5 (replica) fails none;
  - rule 6 (fresh dates) switches off same season, DART and market state, and C142 checked the whole model that
    implies.
  - Written into `program.md` as the keep rule from now on.

## C145–C147: consent's value, a realistic premium case, the summary refreshed (`CASE_NUMBERS.md` §30–31)

- **C145** (`consentval.py`, `analysis_consentval.md`).
  - Method: the C121 replay with every customer emailable, its margin split by the newsletter flag. Each
    customer's list and nudge decisions are their own, so the margin adds up over customers.
  - Check: the flagged part reproduces C121's email-only €7.4k / €14.8k / €29.6k exactly.
  - Consent 38% → 50% / 60% / 75% adds €5.1–5.3k / €9.4–9.7k / €15.8–16.3k a year at 10% win-back (0.86% → 1.16–1.17
    / 1.41–1.43 / 1.79–1.82% of net revenue).
  - An extra consented customer is worth €2.17–€2.24 a year at 10%, €1.1 at 5%, €4.4 at 20%. It is the same
    whether new opt-ins resemble today's flagged or today's unflagged.
  - Paid social at €1 for the unconsented adds €7.7k a year, against €26.5k if they could all be emailed.
- **C146** (`premium_real.py`, `analysis_premium_real.md`). C125's 6-month scores (sample 0) with C121's threshold
  lists, 35% returns, email €0.002 and paid social €1. Share of net revenue at 10% win-back, email only → with
  paid social:
  - premium-shaped 1.17% → 2.26%;
  - strong premium 1.53% → 3.44%;
  - standard 6-month 0.94% → 1.57%;
  - standard 56-day, five samples 0.86% → 1.31%.
  - Consent keeps 65% of the premium base's everyone-reachable 5%-list figure. Paid social adds +1.08% there
    against +0.63% on the standard base; that is a ceiling, since win-back is assumed flat over depth.
- **C147:** V3_SUMMARY.md refreshed with C139–C146, still one page, every number cited. PAGE_FIGURES rows 30–34 added
  (fresh-date lead, reproduction, level in a shift, consent's value, the realistic premium case). Row 24 now points
  to row 34.

## C51. Level calibration (`level.py`, `analysis_level.md`)

- Weekly market churn rates (72 cutoffs). Ridge forecast of r(T) on r(T − 56), the share of the base that bought in
  the last 28 days, and active-customer momentum, fitted on weekly cutoffs whose outcome ended by T; one logit
  shift per window to the level.
- Mean absolute level error: raw model 3.3 points, persistence 3.1, forecast 3.8 (fails at 2020-02-11, −8.3, and
  2020-04-07, −6.0: the lockdowns), best level 0. ECE 0.033 / 0.032 / 0.039 / 0.010. Expected lost value error
  7.6% / 7.7% / 8.4% / 1.7%. Residual persistence (the previous window's miss) was worse (4.3 points, windows 2–6).
- Conclusion: the level must come from outside purchase history (trading forecast, store plans).

## C52. When to contact (`timing.py`, `analysis_timing.md`)

- 1-in-5 customer sample; contact windows [T, T + 56) for five test dates. Silence trigger at X days: at risk 44%
  (X = 7) → 62% (56) → 80% (168); value at risk per contact €16.6 → €17.3 (21–42) → €11.1 (168).
- Equal volume (X = 56, a third of the base per 56 days), value at risk reached per 1,000 active: calendar wave by
  the churn model's expected lost value €10.2k (54% at risk), same wave by an 8-feature hazard model €10.0k (53%),
  personalised value trigger (first time P(lapse | silence) × trailing spend passes θ) €9.0k (40%), silence
  trigger €5.5k (62%), personalised P(lapse) trigger €4.6k (67%).
- Value ranking does the work; timing each customer individually does not add. Caveat: the calendar wave may
  contact the same customer in consecutive waves, a trigger once per silence episode.

## Analysis of the C7 full run (`analysis_c7_full.md`; the best model's is `analysis_best_full.md`)

- Calibration: within a window the reliability curve is close to the diagonal (e.g. 2020-07-28 bins under by
  0.01–0.04), but the window-level mean misses by up to 7 points: 0.552 vs 0.584 (2019-10-22), 0.583 vs 0.634
  (2020-02-11, lockdown), 0.627 vs 0.556 (2020-06-02, reopening). ECE 0.006–0.071. The level is a market-wide shift
  the training cutoffs cannot know; AP is unaffected. For budgeting, recalibrate the level with a market forecast.
- Segments: one-purchase-day customers (23%) churn 86% (AP 0.91, ROC 0.63); loyal 12+ days (12%) churn 19% (AP 0.32).
  ROC-AUC within every frequency band is 0.61–0.67: most of the model's power is *between* bands; inside a band it
  is hard to tell who leaves.
- Errors: "confident churn but bought" are single-purchase newcomers (median 1 purchase day, tenure ~105 d, spend
  6), indistinguishable from the 8× more numerous correct churners. "Confident stay but churned" are loyal heavy
  buyers (median 10–12 days, spend 36–54) who just stop: nothing in purchase data alone flags them.
