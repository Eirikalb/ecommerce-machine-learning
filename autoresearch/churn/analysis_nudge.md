# C114: when to nudge a new customer towards a second purchase

New customers on the Villoid replica: first purchase 2018-12-20 .. 2019-11-05 (8,837, 10,055 a year; first basket EUR 48). Waiting at day k = no purchase in the k days after the first. P = chance of buying in the next 56 days anyway; V = the 6-month value of those who do; value at risk per contact = (1 - P) x V, what a nudge could win back. Message margin at a 10% win-back (messages free); vouchers are also redeemed by the customers who would buy anyway (EUR 5, or 10% of the mean basket = EUR 4.91). Means over the five replica samples (min - max for value at risk).

| waiting at day | share of new customers still waiting | contacts a year | P(buy in next 56 days) | V of those who buy | value at risk per contact | message margin per contact at 10% | voucher break-even, EUR 5 / 10% of basket | full H&M: P / value at risk |
|---|---|---|---|---|---|---|---|---|
| 7 | 89.6% | 8,841 | 20.5% | EUR 116 | EUR 92.2 (89.4 - 95.0) | EUR 4.61 | 2.4% / 2.4% | 25.6% / EUR 81 |
| 14 | 85.8% | 8,466 | 18.8% | EUR 120 | EUR 97.0 (93.0 - 98.6) | EUR 4.85 | 2.1% / 2.1% | 23.5% / EUR 83 |
| 21 | 83.1% | 8,195 | 18.0% | EUR 121 | EUR 99.1 (95.6 - 102.2) | EUR 4.95 | 2.0% / 2.0% | 22.2% / EUR 83 |
| 28 | 80.7% | 7,958 | 17.3% | EUR 120 | EUR 99.3 (95.1 - 104.6) | EUR 4.96 | 1.9% / 1.9% | 21.1% / EUR 84 |
| 35 | 78.5% | 7,747 | 16.7% | EUR 119 | EUR 99.3 (94.5 - 102.6) | EUR 4.97 | 1.8% / 1.8% | 20.0% / EUR 84 |
| 42 | 76.5% | 7,552 | 16.3% | EUR 118 | EUR 98.9 (96.3 - 102.1) | EUR 4.95 | 1.8% / 1.8% | 19.1% / EUR 84 |
| 49 | 74.7% | 7,374 | 15.8% | EUR 117 | EUR 98.5 (97.0 - 101.3) | EUR 4.92 | 1.8% / 1.7% | 18.3% / EUR 84 |
| 56 | 72.9% | 7,195 | 15.2% | EUR 118 | EUR 99.9 (97.2 - 102.2) | EUR 5.00 | 1.7% / 1.6% | 17.5% / EUR 84 |
| 70 | 69.6% | 6,871 | 14.1% | EUR 113 | EUR 97.2 (91.6 - 103.2) | EUR 4.86 | 1.6% / 1.6% | 15.9% / EUR 83 |
| 84 | 66.7% | 6,582 | 13.1% | EUR 108 | EUR 93.8 (90.8 - 100.7) | EUR 4.69 | 1.5% / 1.5% | 14.6% / EUR 82 |

- **Value at risk per contact is a plateau, not a peak:** within 3% of its maximum (EUR 100) from day 14 to day 70, inside the samples' spread. It is lower at day 7 (EUR 92: one in five would buy anyway) and falls after day 70 as the late returners are worth less. Full H&M has the same shape (EUR 81 at day 7, EUR 84 at most).
- **Summed over the customers still waiting, the earliest days carry the most** (day 14: EUR 821,521 a year of value at risk at the replica's size; a message at a 10% win-back is worth EUR 41,076 a year), because later rules reach fewer people.
- **The window is therefore day 14 to about day 70:** early enough to reach most waiting customers, after the first week's quick returners have bought by themselves. A voucher breaks even at a 2.1% win-back at day 14 and 1.6% at day 70, against 6.0% on the churn list. This assumes a won-back new customer is worth as much as one who returned unprompted, which is optimistic. Whether a nudge works better early or late is not in the data: a 50/50 test of day 14 against day 42 settles it.
