# C124: the dormant base (Villoid replica, five samples)

Every earlier figure covers the active base (bought in the 180 days before the date). Here: customers who last bought 6-12 months before, and more than a year before (truncated: the data starts in Sep 2018, so at the four quarterly dates of the C112 year this group holds only those last seen in the data's first months). Means over five samples and four dates (2019-08-06 .. 2020-05-05).

| | active | dormant 6-12 months | dormant 1-2 years |
|---|---|---|---|
| customers at the last date (2020-05-05) | 11,355 | 4,593 | 3,958 |
| customers, mean of the four dates | 10,698 | 4,413 | 2,560 |
| share of revenue in the year before the date | | 11.3% | 14.2% of the year before that |
| buy again unprompted within 56 days | | 11.7% | 6.3% |
| ... within 6 months (first three dates) | | 28.4% | 17.7% |
| 56-day spend of those who come back | | €64 | €59 |

**Who comes back** (both groups together, base rate 10.1% within 56 days):

| ranking | average precision | share of the reactivators in the top 10% |
|---|---|---|
| LightGBM refitted on the dormant base | 0.151 | 18.1% |
| purchase days (frequency) | 0.154 | 21.3% |
| recency | 0.132 | 14.9% |
| BG/NBD P(alive) | 0.082 | 7.3% |

**A win-back email to the top 10% of the dormant base** (by the model's P(come back) × the customer's usual basket), net of an assumed 35% returns; win-back = share of the would-be non-returners who buy because of the email, assumed as for the active list; 10% holdout; four quarterly waves a year:

- per wave 634 customers; 17.0% come back anyway; a returner spends €98 in 56 days.
- per 1,000 contacts: net value at risk €52.8k; message €1,320 / €2,639 / €5,278 at 5 / 10 / 20%; €5 voucher break-even 3.9%.
- per year: 2,280 contacts, margin €3.0k (2.8k – 3.1k) / €6.0k (5.6k – 6.3k) / €11.9k (11.2k – 12.6k) at 5 / 10 / 20% = 0.17% / 0.35% / 0.70% of net revenue.
- consent: 32% of the list carries the newsletter flag (dormant base 32%); by email alone the year is about €1.9k at 10%.

- **The dormant base is big but cold.** The 6-12-month group is about 40% the size of the active base (with the truncated 1-2-year group, about two thirds), it brought about a ninth of the last year's revenue, and a tenth of it comes back within 56 days anyway. Nothing ranks it well: the refitted model, purchase frequency and recency reach an average precision about 1.5 times the base rate; BG/NBD's P(alive) falls below the base rate, worse than random, most likely because it rates long-gone frequent buyers as dead while they are the likeliest to return.
- **A voucher breaks even sooner here than on the active list** (3.9% against 9.9% net of the same returns, CASE_NUMBERS §10), because only one in six on the list would come back anyway.
- **Its money is small and rests on an untested assumption.** A quarterly email to its top 10% is worth about €6.0k a year at 10% (all reachable) and about €1.9k by email to the consented, if dormant customers are won back as often as active ones; they probably are not.
- **It does not change the memo's first 90 days.** Add a quarterly win-back email to the dormant top 10% as a 50/50 test once the two main emails run; it costs nothing but a template, and the test shows whether the win-back holds for customers who have been gone half a year.

