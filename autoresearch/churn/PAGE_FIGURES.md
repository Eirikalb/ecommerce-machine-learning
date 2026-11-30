# Retention case page: the headline figures and where each comes from (C126)

Every figure the case page should quote, with its row in `CASE_NUMBERS.md` and the run behind it. The Villoid
replica, five samples unless marked; euros at €409 per data price unit, 50% margin. Regenerate the table with
`case_numbers.py`, and the runs with the commands in each section's heading.

| # | figure for the page | value | CASE_NUMBERS row | run / saved result |
|---|---|---|---|---|
| 1 | Share of the value at risk the 5% value list reaches | 20.4% (20.3–20.6%) | §1 "share of the value at risk reached" | `replica_sweep.py run`, case_data [c105] |
| 2 | Ranking quality, model against RFM (PR-AUC) | 0.851 vs 0.813 | §1 "PR-AUC, model / RFM" | [c105] |
| 3 | A message per 1,000 contacts of one wave, 10% win-back | €3.7k (€3.7k–3.8k) | §1 "message, 10% win-back" | [c105] |
| 4 | Vouchers on whole segments break even at | 23–39% win-back | §2, segment rows | [c105] |
| 5 | A year of the 4-weekly 5% list, 10% win-back | €19.5k, 0.74% of revenue | §3 row (a) | `annual.py simulate`, `.cache/annual/simulate.json` |
| 6 | The old "~7,000 × €3.7k" shorthand overstates the year by | 34% | §3, note under the table | the same |
| 7 | List + day-14 nudge, customers on both counted once, 10% | €33.9k, 1.29% of revenue | §5, 56-day row | `annual.py combined`, `combined.json` |
| 8 | The same net of an assumed 35% returns | €22.0k; €5 voucher break-even 9.9% | §10, "flat 35%" | `annual.py returns`, `returns_summary.json` |
| 9 | Returns that rise with basket size (35% mean) | list reach 16.0%, voucher 13.3% | §10, "variable" | the same |
| 10 | Unflagged customers' share of the value at risk | 64% | §12, text | `annual.py consent`, `consent_summary.json` |
| 11 | Email to consented customers only, net of returns, 5 / 10 / 20% | €7.4k / €14.8k / €29.6k (0.43 / 0.86 / 1.73% of net revenue) | §12, "nobody (email only)" | the same |
| 12 | … plus paid social at €1 for the rest | €8.0k / €22.5k / €59.7k (0.47 / 1.31 / 3.49%) | §12, "paid social at €1" | the same |
| 13 | **The memo's headline** | €15–23k a year at 10%, 0.9–1.3% of net revenue | §12, rows 11–12 | the same |
| 14 | Ceiling: everyone emailable, no returns, 10% | €63.6k, 2.41% of revenue | §9, "email" | `annual.py channels`, `channels_summary.json` |
| 15 | Paid social at €1 pays only for the top of the list | 17% of the active at 10% | §9, "paid social, mid" | the same |
| 16 | Best email cadence under unsubscribes (0–0.5% per email) | weekly with the 28-day cap: €18.5k → €18.2k at 10% | §13 | `annual.py fatigue`, `fatigue_s*.json` |
| 17 | The day-14 nudge, value at risk per contact | €97 (€93–99); €5 voucher break-even 2.1% | §4, first bullet | `nudge.py run`, `.cache/nudge/summary.json` |
| 18 | What the nudge email shows: first order + colours + department best sellers | MAP@12 0.0335, a hit for 10.9% | §11 | `secondbasket.py`, `.cache/secondbasket/summary.json` |
| 19 | Nudge test, 50/50: readout for +10 / +5 points | week 12 / week 25 | §14, 56-day rows | `nudge.py power`, `power_summary.json` |
| 20 | Value-list test, 50/50, +5 points; 10% holdout alone, +2 points | 5 weeks; 88 weeks | §14, C99 rows | `measure.py`, MEASUREMENT_PLAN.md |
| 21 | Engagement data (simulated), moderate signal, a year | €2.6k (€2.1k–2.9k) | §6, r = 0.4 row | [c105], `simulate.json` |
| 22 | Dormant 6–12 months: customers, unprompted return in 56 days | 4,413 (active 10,698); 11.7% | §15, text | `dormant.py`, `.cache/dormant/summary.json` |
| 23 | Quarterly win-back to the dormant top 10%, 10% | €6.0k a year, 0.35% of net revenue | §15, table | the same |
| 24 | Premium-shaped base on 6 months, 10%, everyone reachable (one sample each); for the realistic case use row 34 | 1.82% / 2.50% of net revenue (standard 1.43%) | §16 | `annual6.py`, `.cache/annual6/programme.json` |
| 25 | Value-based bidding, day 7, constant CPA / diminishing returns | 1.65× / 1.28× | §7 | `bidding.py`, [c105] |
| 26 | Payback at a 400 NOK acquisition cost | month 2–3 (Q1 cohort), 4–6 (Q3) | §7 | `payback.py`, [c105] |
| 27 | The simple model (BG/NBD × spend) against the full model, 10% | 1.29% vs 1.29% of net revenue (+0.2%); 0.25 s vs 44 s per refit | §17 | `annual.py bgonly`, `bgonly_summary.json` |
| 28 | Even 4-weekly schedule against the best calendar with hindsight | €12.8k vs €12.9k a year at 10% (list only) | §18 | `annual.py timing`, `timing_summary.json` |
| 29 | Early second purchase and the next year (association) | €159 vs €68 in the following 12 months | §19 | `nudge.py early`, `early_summary.json` |
| 30 | The ranking's lead over RFM on four dates never used in development | H&M +0.055 (six dates +0.060); replica +0.042 (+0.038) | §28 | `fresh.py report`, `.cache/fresh/summary.json` |
| 31 | Every headline number re-run from a fresh copy of the code | 17 of 17 exact, predictions bit-identical | §24 | `repro_case.py`, `REPRO_CASE.md` |
| 32 | The churn level in a market shift | 7–11 points off in the COVID windows; ±10 points move a window's value at risk −21% / +24% | §28, §29 (C143) | `fresh.py level`, `budget.py`, `BUDGET_SCENARIOS.md` |
| 33 | An extra consented customer, a year (opt-ins like today's customers) | €2.2 at 10% (€1.1 at 5%, €4.4 at 20%); consent 38% → 60%: €14.8k → €24.2–24.5k a year | §30 | `consentval.py`, `.cache/consentval/summary.json` |
| 34 | A premium-shaped base with consent, returns and channel costs, 10% (one sample) | 1.2–2.3% of net revenue (standard 0.9–1.3%) | §31 | `premium_real.py`, `.cache/premium_real/summary.json` |

## The memo checked against CASE_NUMBERS.md

`RETENTION_MEMO.md` quotes 26 figures; all match `CASE_NUMBERS.md` at the section the memo cites:
- 23 are direct quotes.
- 3 are differences of two cited rows: paid social adds €7.7k (€22.5k − €14.8k, §12), almost nothing at 5% (€8.0k −
  €7.4k, §12), and a year about 9% lower when returns rise with basket size (€20.1k against €22.0k, §10).
- One sentence explains a mechanism rather than quoting a figure (with the 28-day cap a weekly list reaches a
  customer about every 5 weeks instead of every 8).

The lines added since were checked the same way:
- C124–C125: the dormant base (§15) and the premium-shaped range (§16).
- C127–C129: the simple model (§17), the calendar (§18) and the early second purchase (§19).
- C134–C146: the reproduction (§24), the fresh dates and the level in a shift (§28–29), consent's value (§30) and
  the realistic premium case (§31). None of them changes a figure in rows 1–29.

**Labels the page must keep next to the money:**
- win-back assumed, not measured;
- returns assumed at 35%;
- the newsletter flag as a consent proxy;
- channel costs assumed;
- the same win-back at every depth;
- the replica, not Villoid's own data.
