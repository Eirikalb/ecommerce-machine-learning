# Retention case: the money in one place (C115; updated through C146)

Every headline euro figure of the retention case on the Villoid replica: €409 per data price unit (4,700 NOK), 50% gross margin, messages free. Each figure is the mean of the five disjoint 2% samples (C104), with the lowest and highest sample in brackets. **One wave** figures are per 1,000 contacts of an isolated list; **per year** figures replay a full year of weekly-refitted waves (C112: 2019-08-06 .. 2020-07-28, 28-day cap on both arms, 10% persistent holdout) and count each customer-day of lost spend once. Annual online revenue of the replica in that year: €2,636.0k (€2,574.9k – €2,661.2k).

## 1. The value list: one wave, per 1,000 contacts

| figure | five samples | source |
|---|---|---|
| value at risk reached by the 5% list | €74.8k (€73.7k – €75.9k) | replica_sweep.py run, [c105] |
| message, 5% win-back | €1.9k (€1.8k – €1.9k) | the same × win-back × 50% |
| message, 10% win-back | €3.7k (€3.7k – €3.8k) | the same × win-back × 50% |
| message, 20% win-back | €7.5k (€7.4k – €7.6k) | the same × win-back × 50% |
| €5 voucher break-even win-back | 6.1% (5.9% – 6.2%) | [c105] |
| share of the value at risk reached: 5% / 10% list | 20.4% (20.3% – 20.6%) / 32.8% (32.4% – 33.0%) | [c105] |
| PR-AUC, model / RFM | 0.851 (0.849 – 0.852) / 0.813 (0.810 – 0.816) | [c105] |

## 2. Segments: per 1,000 customers of a segment, all contacted

| segment | message at 10% | €5 voucher break-even | source |
|---|---|---|---|
| new | €659 (€636 – €666) | 33.4% (32.2% – 36.4%) | [c105] |
| one-off | €598 (€585 – €614) | 38.3% (34.9% – 41.4%) | [c105] |
| loyal, full price | €1,347 (€1,296 – €1,399) | 27.1% (25.9% – 28.6%) | [c105] |
| loyal, deal-seeking | €1,004 (€960 – €1,054) | 39.0% (36.2% – 41.4%) | [c105] |
| occasional, lapsing | €901 (€896 – €909) | 24.5% (24.0% – 25.0%) | [c105] |
| occasional, active | €1,060 (€1,037 – €1,073) | 23.3% (22.9% – 24.2%) | [c105] |

## 3. A year of lists (C112, `annual.py simulate`)

| cadence | contacts a year | value at risk a year | per 1,000 (isolated wave) | margin at 5 / 10 / 20% | share of revenue at 5 / 10 / 20% |
|---|---|---|---|---|---|
| (a) 5% every 4 weeks, 28-day cap | 6,281 (6,191 – 6,350) | €390.6k (€383.0k – €402.8k) | €62.2k (€75.9k) | €9.8k / €19.5k / €39.1k | 0.37% / 0.74% / 1.48% |
| (b) 5% every 8 weeks | 3,150 (3,103 – 3,191) | €239.9k (€236.7k – €246.3k) | €76.2k (€76.2k) | €6.0k / €12.0k / €24.0k | 0.23% / 0.46% / 0.91% |
| (c) 1.25% every week, 28-day cap | 6,314 (6,227 – 6,379) | €383.8k (€377.8k – €389.6k) | €60.8k (€110.7k) | €9.6k / €19.2k / €38.4k | 0.36% / 0.73% / 1.46% |
| 10% every 4 weeks, 28-day cap | 12,562 (12,444 – 12,693) | €604.1k (€595.9k – €618.3k) | €48.1k (€60.7k) | €15.1k / €30.2k / €60.4k | 0.57% / 1.15% / 2.29% |
| 5% every 4 weeks, no cap | 6,277 (6,193 – 6,341) | €358.9k (€353.0k – €368.3k) | €57.2k (€75.9k) | €9.0k / €17.9k / €35.9k | 0.34% / 0.68% / 1.36% |

Cadence (a) at 10%: €19.5k (€19.1k – €20.1k). The old shorthand "~7,000 contacts × €3.7k per 1,000" (€26.2k) is 34% too high: it counts the holdout as contacts and ignores that the cap pushes alternate waves down the ranking.

## 4. The second-purchase nudge (C114)

- **Per contact, day 14** (five samples, `nudge.py`): value at risk €97 (€93 – €99), message at 10% €5, €5 voucher break-even 2.1%. The value of a won-back customer is the 6-month spend of those who return unprompted (€120).
- **Per year, in the C112 year** (`annual.py combined`): 5,760 (5,666 – 5,839) contacts after the 10% holdout (C114's 8,500 a year was all waiting customers of the Dec 2018 – Nov 2019 cohorts, holdout included).

| nudge valued at | value of a won-back customer | margin at 5 / 10 / 20% | share of revenue at 10% |
|---|---|---|---|
| 56 days after the nudge (like the list) | €60 (€59 – €62) | €7.2k / €14.3k / €28.7k | 0.54% |
| 6 months (C114) | €116 (€111 – €119) | €13.8k / €27.6k / €55.2k | 1.05% |

## 5. The combined programme: list (a) + day-14 nudge, customers on both counted once

184 (160 – 205) nudge contacts a year are also treated on the value list within 56 days of the nudge; they are counted on the list only.

| nudge valued at | margin at 5% | 10% | 20% | share of revenue at 5 / 10 / 20% |
|---|---|---|---|---|
| 56 days (like-for-like with the list) | €16.9k (€16.5k – €17.2k) | €33.9k (€33.0k – €34.5k) | €67.7k (€65.9k – €68.9k) | 0.64% / 1.29% / 2.57% |
| 6 months | €23.6k (€22.6k – €24.0k) | €47.1k (€45.3k – €48.1k) | €94.2k (€90.6k – €96.1k) | 0.89% / 1.79% / 3.58% |

## 6. Engagement and uplift per year, on C112's contact counts

Simulations (C101, C102), not measured effects. Gain per 1,000 contacts of an isolated wave × contacts a year × the cadence's depth factor (5% list 0.82, 10% list 0.79).

| figure | per 1,000 (isolated wave) | per year, recomputed | the outline had |
|---|---|---|---|
| moderate engagement signal (r = 0.4), messages at 10%, 5% list | €507 (€411 – €552) | €2.6k (€2.1k – €2.9k) | about €3.5k (€2.9k–3.9k), on ~7,000 contacts |
| strong engagement signal (r = 0.6), one sample | €1,114 | €5.6k | about €8k |
| uplift model vs today's list, mid-risk effects, 10% list | €317 (€304 – €339) | €3.2k (€3.0k – €3.4k) | up to €4.6k (€4.3k–4.7k), on ~14,000 contacts |
| the same, sleeping-dog effects | €206 (€194 – €221) | €2.0k (€1.9k – €2.2k) | |

## 7. Acquisition: bidding and payback

| figure | five samples | source |
|---|---|---|
| value per krone, bids ∝ calibrated value, day 0 / day 7 (constant CPA) | 1.57× (1.51× – 1.63×) / 1.65× (1.59× – 1.71×) | bidding.py, [c105] |
| the same with diminishing returns, day 7 | 1.28× (1.26× – 1.29×) | [c105] |
| 2019 Q1 cohort: 12-month margin per new customer / payback month at 400 NOK | 895 NOK (867 NOK – 930 NOK) / month 2–3 | payback.py, [c105] |
| 2019 Q3 cohort: 12-month margin per new customer / payback month at 400 NOK | 631 NOK (593 NOK – 668 NOK) / month 4–6 | payback.py, [c105] |

## 8. Sensitivity: a premium-shaped base (C113, one sample each)

| | replica | premium (basket ×1.5, gap ×1.6) | strong (×2, ×2.5) |
|---|---|---|---|
| message at 10%, per 1,000, 56 days | €3.7k | €5.0k | €6.0k |
| voucher of 10% of the basket: break-even, 56 days | 5.9% | 4.7% | 3.4% |
| the same on 6 months: message at 10% / break-even | €5.9k / 4.2% | €9.2k / 3.2% | €13.0k / 2.3% |

## 9. Contact cost per channel (C118, `annual.py channels`; assumed costs)

Email €0.002, app push €0, SMS €0.05–0.10, paid social €0.50–2.00 per customer reached; everyone reachable; win-back assumed equal at every depth (a ceiling for deep lists). Each 4-weekly wave lists every eligible customer whose expected lost value × win-back × 50% exceeds the cost; plus the day-14 nudge where it pays.

| channel | list per wave (share of the active) at 10% | margin a year, list + nudge, at 5 / 10 / 20% | share of revenue at 10% (min – max) |
|---|---|---|---|
| app push, €0.000 | 5,267 (54%) | €31.9k / €63.7k / €127.4k | 2.42% (2.38% – 2.47%) |
| email, €0.002 | 5,267 (54%) | €31.7k / €63.6k / €127.3k | 2.41% (2.37% – 2.46%) |
| SMS, low, €0.050 | 5,246 (54%) | €28.8k / €60.4k / €124.0k | 2.29% (2.25% – 2.34%) |
| SMS, high, €0.100 | 5,128 (53%) | €26.6k / €57.6k / €120.8k | 2.19% (2.15% – 2.23%) |
| paid social, low, €0.500 | 3,147 (33%) | €13.9k / €42.7k / €102.9k | 1.62% (1.58% – 1.66%) |
| paid social, mid, €1.000 | 1,653 (17%) | €5.1k / €27.7k / €85.4k | 1.05% (1.01% – 1.08%) |
| paid social, high, €2.000 | 546 (6%) | €0.6k / €10.2k / €55.4k | 0.39% (0.35% – 0.41%) |

## 10. Net of returns (C119, `annual.py returns`; assumed return rates)

No returns in the data. Flat 25 / 35 / 50% of spend, or a per-basket rate rising with items and with repeated product types in the basket (a multi-size stand-in), scaled to a 35% mean.

| returns | 5% list reach of net value at risk | €5 voucher break-even | programme at 10% a year | share of gross / net revenue at 10% |
|---|---|---|---|---|
| none | 20.3% | 6.1% | €33.9k | 1.29% / 1.29% |
| flat 25% | 20.3% | 8.4% | €25.4k | 0.96% / 1.29% |
| flat 35% | 20.3% | 9.9% | €22.0k | 0.84% / 1.29% |
| flat 50% | 20.3% | 13.4% | €16.9k | 0.64% / 1.29% |
| variable, mean 35% | 16.0% | 13.3% | €20.1k | 0.76% / 1.17% |

## 11. What the second-purchase email shows (C116, C120, `secondbasket.py`)

4 first-order articles + 4 other colours of those styles + 4 department best sellers: MAP@12 0.0335 (0.0285 – 0.0357), at least one hit 10.9%; global best sellers 0.0039, CLIP-similar 0.0027. On the premium bases (one sample each) the same mix wins: 0.0282 / 0.0245.

## 12. Consent (C121, `annual.py consent`; the newsletter flag as a proxy, 35% returns)

38% of the active base carries the newsletter flag; the unflagged hold 64% of the year's value at risk (68% of the 5% list's). Email (€0.002) to the flagged only; the rest by paid social or not at all; win-back flat over depth.

| unflagged reached by | margin a year at 5 / 10 / 20% | share of net revenue at 5 / 10 / 20% |
|---|---|---|
| nobody (email only) | €7.4k / €14.8k / €29.6k | 0.43% / 0.86% / 1.73% |
| paid social at €1 | €8.0k / €22.5k / €59.7k | 0.47% / 1.31% / 3.49% |
| paid social at €2 | €7.5k / €16.1k / €45.0k | 0.44% / 0.94% / 2.63% |

## 13. Unsubscribes (C122, `annual.py fatigue`; assumed rates, consented customers, 35% returns)

| unsubscribe per email | best cadence and depth | margin a year at 10% | unsubscribed by year end | 4-weekly, as deep as the cap allows |
|---|---|---|---|---|
| 0.0% | weekly, 28-day cap, 100% | €18.5k | 0.0% | €14.7k |
| 0.1% | weekly, 28-day cap, 100% | €18.4k | 0.7% | €14.7k |
| 0.3% | weekly, 28-day cap, 100% | €18.3k | 2.0% | €14.6k |
| 0.5% | weekly, 28-day cap, 100% | €18.2k | 3.4% | €14.6k |

## 14. How long the tests take (C117 `nudge.py power`; C99 `measure.py`, MEASUREMENT_PLAN.md)

Two-sided 5% test, 80% power. Nudge: about 120 new customers a week still waiting at day 14 (five samples).

| test | natural rate | lift | weeks to enrol, 50/50 | with a 10% holdout | weeks to the readout, 50/50 |
|---|---|---|---|---|---|
| second-purchase nudge, 56 days | 17.6% | +3 points | 45 | 118 | 53 |
| second-purchase nudge, 56 days | 17.6% | +5 points | 17 | 43 | 25 |
| second-purchase nudge, 56 days | 17.6% | +10 points | 4 | 11 | 12 |
| second-purchase nudge, 182 days | 38.5% | +3 points | 69 | 191 | 95 |
| second-purchase nudge, 182 days | 38.5% | +5 points | 25 | 69 | 51 |
| second-purchase nudge, 182 days | 38.5% | +10 points | 6 | 17 | 32 |
| the weekly value list (C99) | | +2 points | 32 | 88 | |
| the weekly value list (C99) | | +5 points | 5 | | |

## 15. The dormant base (C124, `dormant.py`; 35% returns, win-back assumed as for the active list)

Dormant 6–12 months: 4,413 customers (active 10,698), 11.3% of the last year's revenue, 11.7% buy again within 56 days and 28.4% within 6 months unprompted (1–2 years: 6.3% in 56 days). Ranking who comes back (average precision, base 0.101): refitted model 0.151, frequency 0.154, recency 0.132, BG/NBD 0.082.

| quarterly win-back email to the top 10% of the dormant base | 5% | 10% | 20% |
|---|---|---|---|
| message per 1,000 contacts | €1,320 | €2,639 | €5,278 |
| margin a year (2,280 contacts) | €3.0k (€2.8k – €3.1k) | €6.0k (€5.6k – €6.3k) | €11.9k (€11.2k – €12.6k) |
| share of net revenue | 0.17% | 0.35% | 0.70% |

€5 voucher break-even 3.9%; 32% of the list carries the newsletter flag.

## 16. The programme scored on 6 months, standard and premium-shaped (C125, `annual6.py`; 35% returns)

5% list every 4 weeks + day-14 nudge, 182-day windows, Sep 2019 – Mar 2020 annualised, one sample per base, everyone reachable.

| base | margin a year at 5 / 10 / 20% | share of net revenue at 5 / 10 / 20% |
|---|---|---|
| standard replica | €12.3k / €24.5k / €49.1k | 0.71% / 1.43% / 2.86% |
| premium (basket ×1.5, gap ×1.6) | €16.5k / €32.9k / €65.8k | 0.91% / 1.82% / 3.63% |
| strong premium (×2, ×2.5) | €19.5k / €39.0k / €78.0k | 1.25% / 2.50% / 5.00% |

## 17. The simple model: BG/NBD × trailing spend (C127, `annual.py bgonly`; 35% returns)

| | full model | BG/NBD × spend |
|---|---|---|
| programme margin a year at 5 / 10 / 20% | €11.0k / €22.0k / €44.0k | €11.0k / €22.1k / €44.1k |
| share of net revenue at 10% | 1.29% | 1.29% (+0.2%, -0.5% – +0.8% per sample) |
| fit time per refit / inputs | 44 s / 74 features | 0.25 s / the purchase log (4 numbers per customer) |

## 18. When in the year (C128, `annual.py timing`; 35% returns, list only)

One wave's net value at risk per 1,000 contacts: highest in 2019-12 (€56.2k), lowest in 2020-05 (€42.6k); sale-heavy windows €52.3k against €49.2k. Schedules of 13 waves of 5%, at 10% win-back:

| schedule | list margin a year at 10% | share of net revenue |
|---|---|---|
| even every 4 weeks (mean of the four offsets) | €12.8k | 0.74% |
| best 13 weeks, hindsight (realised value) | €12.9k | 0.75% |
| best 13 weeks, by the model's predicted value | €12.2k | 0.71% |

## 19. An early second purchase and the next year (C129, `nudge.py early`; association only)

New customers still waiting at day 14: those who buy again in days 15–70 spend €159 in the following 12 months against €68 for matched customers not back by day 70 (gap €91, €84 – €99); 22.3% against 50.2% buy nothing in that year. A ceiling, not a nudge effect.

## 20. Stronger classic models in BG/NBD's slot (C130, `lifetime.py`; cadence (a) + nudge, 35% returns)

Kept only if better than BG/NBD on every sample by more than BG/NBD's own range across the samples.

| model × value term | PR-AUC | 5% list reach | programme margin a year at 10% | vs BG/NBD, mean (per sample) | kept |
|---|---|---|---|---|---|
| BG/NBD × trailing spend (C127) | 0.835 | 20.3% | €22.1k |  | baseline |
| Pareto/NBD × trailing spend | 0.840 | 20.3% | €22.0k | €-10 (€-97 – €75) | no |
| BG/NBD per tenure band | 0.839 | 20.5% | €22.1k | €58 (€-64 – €262) | no |
| BG/NBD per first-basket band | 0.837 | 20.3% | €22.1k | €12 (€-25 – €31) | no |
| BG/NBD on the last 12 months | 0.829 | 20.3% | €22.0k | €-19 (€-53 – €23) | no |
| BG/NBD × Gamma-Gamma spend | 0.835 | 18.2% | €21.2k | €-873 (€-1,043 – €-730) | no |

## 21. The churn level for a budget (C131, `nowcast.py`; full H&M, weekly cutoffs Oct 2019 – Jul 2020)

Mean absolute error of the active base's 56-day churn rate, in percentage points.

| nowcast | every week (41) | the 20 weeks with a year earlier (2020-03-17 .. 2020-07-28) | the six test dates |
|---|---|---|---|
| the churn model's mean prediction | | | 3.3 |
| last observed rate | 4.0 | 5.4 | 3.1 |
| same weeks last year |  | 2.7 | 2.6 (3 dates) |
| market signals at T (ridge) | 3.5 | 4.1 | 3.2 |
| buying in the window's first week | 3.0 | 2.8 | 3.1 |

## 22. A sequence model for loyal stoppers (C132, `seqmodel.py`; full H&M, six dates)

A GRU over the last 52 weeks blended in at 0.25: loyal-segment PR-AUC +0.0014, overall -0.0002 on average (lower at 4 of 6 dates). Not kept; the euro figures above do not change.

## 23. A model borrowed from a big retailer (C133, `borrow.py`; cadence (a) + nudge, 35% returns)

Trained on full H&M (stores and online) at each wave date and applied as is to the replica, features from the replica's own log.

| model | PR-AUC | 5% list reach | level error (points) | programme margin a year at 10% | vs own model, mean (per sample) |
|---|---|---|---|---|---|
| the replica's own model (C112) | 0.848 | 20.3% | 4.0 | €22.0k |  |
| BG/NBD on the replica × spend (C127) | 0.835 | 20.3% | 5.0 | €22.1k | €32 (€-120 – €172) |
| H&M-trained model, as is | 0.855 | 20.8% | 3.6 | €22.2k | €231 (€145 – €393) |
| H&M-trained, level shifted | 0.855 | 20.8% | 3.3 | €22.3k | €254 (€96 – €449) |
| 50/50 blend with the own model | 0.854 | 20.8% | 3.6 | €22.2k | €192 (€100 – €246) |
| BG/NBD fitted on H&M × spend | 0.832 | 20.2% | 7.0 | €22.0k | €-20 (€-221 – €138) |

## 24. Reproduced from a fresh copy (C134, `REPRO_CASE.md`)

The headline numbers of sections 1, 3, 5 and 17 (and H&M's PR-AUC 0.830 and 20.9% reach) re-run from a fresh worktree with an empty cache: all 17 exact, every prediction behind them bit-identical.

## 25. Who the list contacts (C135, `listmix.py`; no money)

Groups whose share of the value list is under half (or over twice) their share of the active base: placeholder code (replica: 1.0% of the list, 2.9% of the base, 1.9% of the value at risk); placeholder code (full H&M: 2.0% of the list, 5.1% of the base, 3.9% of the value at risk); store only (0%) (full H&M: 1.9% of the list, 24.3% of the base, 14.0% of the value at risk); mostly store (< 50%) (full H&M: 2.4% of the list, 8.5% of the base, 7.9% of the value at risk). None is over-contacted by more than 2×.

## 26. Ranking by lost value directly (C136, `direct.py`; replica: cadence (a) + nudge, 35% returns)

| ranking | 5% list reach, full H&M (6 dates) | 5% list reach, replica (13 wave dates) | programme margin a year at 10% | vs today, mean (per sample) |
|---|---|---|---|---|
| P(churn) × trailing spend (today) | 20.9% | 20.3% | €22.0k |  |
| BG/NBD × trailing spend | 20.4% | 20.3% | €22.1k | €32 (€-120 – €172) |
| one Tweedie model on lost value | 20.5% | 19.5% | €21.6k | €-437 (€-622 – €-259) |
| one Tweedie model on shortfall | 17.8% | 18.1% | €21.2k | €-828 (€-958 – €-632) |
| spend-weighted classifier × spend | 20.8% | 19.8% | €21.9k | €-127 (€-172 – €-75) |

## 27. Choosing the action per customer (C137, `policy.py`; SIMULATION, C102's uplift shapes, mean 3 points)

List only (no nudge), value net of 35% returns, email to the newsletter-flagged only, paid social €1, a €5 voucher doubling the message's effect. Margin a year:

| policy | mid-risk | risk | sleeping dogs |
|---|---|---|---|
| email the 5% value list | €3.4k (€3.3k – €3.6k) | €1.9k (€1.9k – €2.0k) | €3.0k (€2.9k – €3.2k) |
| email every flagged customer the cap allows | €10.8k (€10.5k – €11.1k) | €6.5k (€6.4k – €6.6k) | €8.4k (€8.2k – €8.9k) |
| action table on the case's assumption | €10.6k (€10.2k – €11.0k) | €6.5k (€6.4k – €6.7k) | €8.3k (€7.9k – €8.8k) |
| action table, uplift known | €12.5k (€11.9k – €13.1k) | €6.5k (€6.4k – €6.7k) | €9.4k (€9.0k – €10.0k) |

## 28. Fresh dates never used in development (C139–C141, `fresh.py`)

2019-11-22, 2020-01-17, 2020-03-13, 2020-05-08 (Fridays between the six test dates), trained only on outcomes known before each date; nothing tuned on them.

| | full H&M, fresh | full H&M, six dates | replica, fresh (5 samples) | replica, six dates |
|---|---|---|---|---|
| PR-AUC, model | 0.824 | 0.830 | 0.841 (0.839 – 0.842) | 0.851 (0.849 – 0.852) |
| PR-AUC, RFM / BG/NBD alone | 0.769 / 0.801 | 0.770 / 0.803 | 0.799 / 0.825 | 0.813 / 0.838 |
| lead over RFM | +0.055 | +0.060 | +0.042 (+0.039 – +0.046) | +0.038 (+0.036 – +0.042) |
| 5% list reach | 20.7% | 20.9% | 20.6% | 20.4% |
| churn level error, raw model (points) | 5.0 | 3.3 (§21) | -0.5 on average (-5.3 to +6.3) | |

Kept steps, PR-AUC gain on the fresh dates (the final model minus the model without the step) against the gain logged when the step was merged: lifetime model as input (BG/NBD) +0.0004 (logged +0.0072); neighbours (postal-code churn) +0.0037 (logged +0.0030); customer attributes +0.0024 (logged +0.0034); what they buy (mix, departments, discounts) +0.0004 (logged +0.0019); same season last year -0.0002 (logged +0.0009); DART boosting -0.0005 (logged +0.0008); market state -0.0005 (logged +0.0008); co-buyers (product churn) +0.0003 (logged +0.0006).

## 29. A pre-registered simplification, budget scenarios and the keep rule (C142–C144)

- **C142** (`PREREG_C142.md`, `analysis_simplify.md`): the final model without same season, market state and DART, on the six test dates over two seeds. It loses +0.0019 PR-AUC (0/6 dates within 0.0005) and -0.09 points of 5% reach. Not accepted, so the default stays. Fit 27 s against 173 s. The euro figures above do not change.
- **C143** (`BUDGET_SCENARIOS.md`), churn level 10 points below / as planned / 10 points above:
  - value at risk per 8-week window €99.6k / €125.7k / €156.3k;
  - the 5% list's margin a year at 10% €9.8k / €12.7k / €16.1k;
  - customers a €1 contact pays for, per wave: 1,029 / 1,678 / 2,437.
  Re-plan at 3 points after the first week: it fires in 7 of 41 weeks and catches 4 of 12 large misses.
- **C144** (`analysis_keeprule.md`, `program.md`): the early-winner loop's six-part rule, replayed on the kept steps. It would have switched off same season, DART and market state at the fresh-date check, and rejected C19b's article-level part.

## 30. What email consent is worth (C145, `consentval.py`; the C121 replay, 35% returns)

Today 38.0% of the base at an average wave carries the newsletter flag. New opt-ins assumed to look like today's flagged, or like today's unflagged:

| consent share | margin a year at 10%, opt-ins like the flagged / like the unflagged | share of net revenue |
|---|---|---|
| 38.0% (today) | €14.8k | 0.86% |
| 50.0% | €20.1k / €19.9k | 1.17% / 1.16% |
| 60.0% | €24.5k / €24.2k | 1.43% / 1.41% |
| 75.0% | €31.1k / €30.6k | 1.82% / 1.79% |

Per extra consented customer, a year: €1.12 / €2.24 / €4.49 at 5 / 10 / 20% win-back (opt-ins like the flagged); €1.08 / €2.17 / €4.34 (like the unflagged). This is the most an opt-in campaign could spend per new opt-in, per year the consent lasts.

## 31. A realistic premium scenario (C146, `premium_real.py`; 6-month scoring, sample 0, consent, 35% returns, email €0.002, paid social €1)

| base | everyone reachable, 5% list | consent, email only | consent + paid social €1 |
|---|---|---|---|
| standard, five samples, 56 days | 0.64% / 1.29% / 2.57% | 0.43% / 0.86% / 1.73% | 0.47% / 1.31% / 3.49% |
| standard, 6 months | 0.71% / 1.43% / 2.86% | 0.47% / 0.94% / 1.88% | 0.56% / 1.57% / 3.93% |
| premium-shaped (×1.5, ×1.6), 6 months | 0.91% / 1.82% / 3.63% | 0.59% / 1.17% / 2.35% | 0.83% / 2.26% / 5.64% |
| strong premium (×2, ×2.5), 6 months | 1.25% / 2.50% / 5.00% | 0.77% / 1.53% / 3.07% | 1.28% / 3.44% / 8.34% |

Shares of net revenue at 5 / 10 / 20% win-back.

## 32. Figures elsewhere that disagree

Checked against CASE_OUTLINE.md, REPORT.md and BRIEF.md. REPORT.md and BRIEF.md agree with sections 1–2 and 7 (they quote sample 0, inside the five-sample ranges). The CASE_OUTLINE.md figures below were corrected in the same change (C115); the table keeps what they said.

| where | says | should say |
|---|---|---|
| CASE_OUTLINE §12, engagement | about 7,000 contacts a year; a moderate signal adds about €3.5k, a strong one about €8k | 6,281 contacts; €2.6k (€2.1k–€2.9k) and €5.6k |
| CASE_OUTLINE §12, uplift (twice) | about 14,000 contacts a year; up to €4.6k (€4.3k–4.7k) | 12,562 contacts; up to €3.2k (€3.0k–€3.4k) |
| CASE_OUTLINE §14, nudge | about 8,500 contacts a year; €41k a year at 10% | in the C112 year after the holdout: 5,760 contacts, €27.6k (6-month value) or €14.3k (56 days) |
| CASE_OUTLINE §11, "a wave is 544 contacts" | 544 | 544 listed, about 480 treated after the 10% holdout (not wrong, but the per-year figures need the treated count) |

