# C113: a premium-shaped customer base

Villoid is a premium multi-brand e-tailer: its customers likely buy less often and in larger baskets than H&M's online customers. Two premium replicas are drawn from H&M's 1.1M online customers like the replica (online purchases only, 22,252 customers), but with weights on the customer's basket (online spend per purchase day) and on the median gap between purchase days. The share of one-purchase-day customers is held at the base's 37.6%, so frequency falls through longer gaps, not through picking people who stop. Six test dates, the churn model refitted on each replica; means over the dates.

| | Villoid replica | premium (basket x1.5, gap x1.6) | strong premium (basket x2, gap x2.5) |
|---|---|---|---|
| mean basket (spend per purchase day) | EUR 49 | EUR 68 | EUR 84 |
| purchase days per customer, 2 years | 5.00 | 3.87 | 2.77 |
| median gap between purchase days (repeat customers) | 56 days | 104 days | 194 days |
| transactions | 445,417 | 467,555 | 407,435 |
| active customers at a date | 10,880 | 10,755 | 9,736 |
| 56-day churn rate of the active | 67.7% | 73.6% | 82.0% |
| PR-AUC: model / BG/NBD | 0.852 / 0.837 | 0.869 / 0.861 | 0.911 / 0.899 |
| 5% list reach: model / BG/NBD x spend | 20.5% / 20.5% | 20.9% / 20.9% | 21.5% / 21.4% |
| 10% list reach: model / BG/NBD x spend | 33.0% / 33.1% | 33.0% / 33.3% | 33.9% / 33.9% |
| 5% list per 1,000 contacts: value at risk | EUR 74,758 | EUR 100,549 | EUR 120,697 |
| ... churners | 587 | 689 | 786 |
| ... message at 10% win-back | EUR 3,738 | EUR 5,027 | EUR 6,035 |
| ... EUR 5 voucher break-even | 6.0% | 3.3% | 1.9% |
| ... voucher of 10% of the mean basket: value / break-even | EUR 4.91 / 5.9% | EUR 6.85 / 4.7% | EUR 8.42 / 3.4% |

Segments (C76 rules): share of the active base, 56-day churn, voucher break-even for EUR 5 / 10% of the mean basket:

| segment | Villoid replica | premium (basket x1.5, gap x1.6) | strong premium (basket x2, gap x2.5) |
|---|---|---|---|
| new | 17%, churn 84%, 32% / 31% | 16%, churn 88%, 11% / 21% | 16%, churn 93%, 4% / 12% |
| one-off | 17%, churn 88%, 37% / 34% | 23%, churn 88%, 12% / 25% | 34%, churn 90%, 6% / 18% |
| loyal, full price | 15%, churn 37%, 27% / 27% | 10%, churn 38%, 21% / 30% | 5%, churn 41%, 17% / 31% |
| loyal, deal-seeking | 8%, churn 35%, 41% / 40% | 5%, churn 39%, 28% / 41% | 2%, churn 43%, 22% / 41% |
| occasional, lapsing | 24%, churn 74%, 25% / 24% | 25%, churn 74%, 16% / 26% | 24%, churn 77%, 12% / 28% |
| occasional, active | 19%, churn 66%, 23% / 22% | 21%, churn 72%, 13% / 20% | 20%, churn 79%, 8% / 17% |

**On a 6-month horizon** (horizon6m.py's task: no purchase in 182 days; value at risk = trailing spend x 182/180; four test dates 2019-10-22 .. 2020-03-24):

| | Villoid replica | premium (basket x1.5, gap x1.6) | strong premium (basket x2, gap x2.5) |
|---|---|---|---|
| 6-month churn rate of the active | 41.9% | 45.0% | 53.5% |
| PR-AUC: model / BG/NBD | 0.681 / 0.658 | 0.664 / 0.643 | 0.703 / 0.667 |
| 5% list reach: model / BG/NBD x spend | 20.0% / 20.3% | 21.7% / 22.7% | 23.0% / 23.7% |
| 10% list reach: model / BG/NBD x spend | 31.9% / 32.3% | 33.1% / 34.8% | 35.5% / 36.3% |
| 5% list per 1,000: 6-month value at risk / message at 10% | EUR 118,720 / EUR 5,936 | EUR 184,699 / EUR 9,235 | EUR 260,847 / EUR 13,042 |
| voucher break-even: EUR 5 / 10% of basket | 4.3% / 4.2% | 2.3% / 3.2% | 1.3% / 2.3% |

- With 104-194-day gaps, 56 days mostly measures the normal gap (74-82% "churn"). Over 6 months the churn rate is 45-53%, the lists reach slightly more of the value at risk, and BG/NBD x spend matches or beats the model: for a premium base, score on 6 months, and the simple model is enough.

