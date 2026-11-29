# C137 (SIMULATION): choosing the action per customer

Villoid replica, five samples, the C112 year's 13 four-weekly waves (28-day cap, 10% holdout). The churn model's P(churn) taken as the truth; a message's uplift follows one of C102's three shapes (mean 3 points); a €5 voucher doubles it and is paid by everyone who buys; value net of 35% returns; email €0.002 to the newsletter-flagged only, paid social €1 to anyone. Policies are tables over 50 cells (5 risk bands × 5 value bands × flagged or not). Margin a year, mean of the samples (lowest – highest), the nudge left out.

| policy | true shape: mid-risk | true shape: risk | true shape: sleeping dogs |
|---|---|---|---|
| A: email the 5% value list (today) | €3.4k | €1.9k | €3.0k |
| A+: email every flagged customer the cap allows | €10.8k (+7.4k) | €6.5k (+4.6k) | €8.4k (+5.4k) |
| U: action table on the case's assumption (uplift ∝ risk) | €10.6k (+7.2k) | €6.5k (+4.6k) | €8.3k (+5.3k) |
| Ke: email or not, true uplift known | €10.8k (+7.4k) | €6.5k (+4.6k) | €8.4k (+5.4k) |
| K: action table, true uplift known | €12.5k (+9.0k) | €6.5k (+4.6k) | €9.4k (+6.4k) |

In brackets: against A. With the voucher tripling the message's effect instead of doubling it: mid-risk: U 10.6k, K 12.5k; risk: U 6.6k, K 6.6k; sleeping dogs: U 8.3k, K 9.4k.

Contacts a year under the mid-risk shape (email / voucher / paid social, mean of the samples): A 2,130 / 0 / 0; A+ 26,024 / 0 / 0; U 25,986 / 38 / 591; K 26,024 / 0 / 7,440.

- **Most of the gain over today's list is depth, not action choice.** Emailing every flagged customer the cap allows (A+) earns +7.4k, +4.6k and +5.4k a year over the 5% list under the three shapes, as CASE_NUMBERS §9 and §12 found with a flat win-back: email is nearly free, so whoever responds at all is worth an email. This rests on uplift reaching beyond the top 5%, which only a test can show.
- **Choosing the action without knowing uplift adds nothing:** the table built on the case's assumption (U) against A+: €-224, €+43 and €-190 a year. It sends paid social and a few vouchers to the highest-risk, highest-value cells, which is right only if uplift rises with risk.
- **Once uplift is known, the choice adds €1.7k a year under the mid-risk shape and €0.9k under sleeping dogs** (+15% and +11%), and €+43 under the risk shape. Nearly all of it is paid social to unflagged high-value customers in the bands that respond (low and middle risk under mid-risk). Whom not to email (Ke) adds nothing: no cell's average email loses money, even with sleeping dogs.
- **The €5 voucher does not pay its way** on this base: every buyer redeems it. With the voucher doubling the message's effect it wins only the top risk and value cell, and only if uplift rises with risk; tripling it, it wins the top value band in the upper two or three risk bands, yet the year's margin moves by less than €0.1k.
- **Order of work:** email every consented customer first (the depth gain needs no uplift model, only the holdout to confirm it), then randomise paid social and vouchers by cell to learn uplift (C102: the waves needed), and only then let the table choose actions.

**U (case's assumption)** (sample 0; rows: risk band, lowest first; columns: value band, lowest first; flagged | unflagged; · nothing, E email, V voucher, S paid social):

| risk band | flagged | unflagged |
|---|---|---|
| 1 | `EEEEE` | `·····` |
| 2 | `EEEEE` | `·····` |
| 3 | `EEEEE` | `·····` |
| 4 | `EEEEE` | `····S` |
| 5 | `EEEEV` | `····S` |

**K, mid-risk** (sample 0; rows: risk band, lowest first; columns: value band, lowest first; flagged | unflagged; · nothing, E email, V voucher, S paid social):

| risk band | flagged | unflagged |
|---|---|---|
| 1 | `EEEEE` | `····S` |
| 2 | `EEEEE` | `····S` |
| 3 | `EEEEE` | `····S` |
| 4 | `EEEEE` | `·····` |
| 5 | `EEEEE` | `·····` |

**K, risk** (sample 0; rows: risk band, lowest first; columns: value band, lowest first; flagged | unflagged; · nothing, E email, V voucher, S paid social):

| risk band | flagged | unflagged |
|---|---|---|
| 1 | `EEEEE` | `·····` |
| 2 | `EEEEE` | `·····` |
| 3 | `EEEEE` | `·····` |
| 4 | `EEEEE` | `····S` |
| 5 | `EEEEV` | `····S` |

**K, sleeping dogs** (sample 0; rows: risk band, lowest first; columns: value band, lowest first; flagged | unflagged; · nothing, E email, V voucher, S paid social):

| risk band | flagged | unflagged |
|---|---|---|
| 1 | `EEEEE` | `·····` |
| 2 | `EEEEE` | `····S` |
| 3 | `EEEEE` | `····S` |
| 4 | `EEEEE` | `·····` |
| 5 | `EEEEE` | `·····` |

