# C18: contribution saved per 1,000 contacts (list = top 5% of the base)

Assumptions: gross margin 50% on recovered spend; one basket = the base's mean spend per purchase day (data units 0.0972; EUR 40 assumed). Value at risk = trailing-180-day spend × horizon/180 of the listed customers who churned. Win-back rate = share of contacted would-be churners kept by the contact; it must be measured with a holdout. Three offers: a message with no incentive (cost ~0), a fixed EUR 5 voucher and a 10%-of-one-basket voucher; a voucher is redeemed by every listed customer who buys, i.e. all non-churners (who would have bought anyway) and the won-back churners. Means over the test windows (56 days: 6 windows; 6 months: 4).

## Horizon 56 days: net contribution per 1,000 contacts, EUR

| list | churners per 1,000 | value at risk per 1,000 (EUR) | share of all value at risk | message, 5% | message, 10% | message, 20% | EUR 5 voucher, 5% | EUR 5 voucher, 10% | EUR 5 voucher, 20% | break-even win-back: EUR 5 / 10% voucher |
|---|---|---|---|---|---|---|---|---|---|---|
| expected lost value (model) | 548 | 64,213 | 20.8% | +1,605 | +3,211 | +6,421 | -793 | +676 | +3,613 | 7.7% / 23.9% |
| P(churn) only | 949 | 10,813 | 3.5% | +270 | +541 | +1,081 | -222 | -189 | -123 | 38.6% / 8.6% |
| recency | 807 | 10,772 | 3.5% | +269 | +539 | +1,077 | -896 | -829 | -694 | 71.4% / 32.9% |
| top trailing spend | 228 | 43,612 | 14.1% | +1,090 | +2,181 | +4,361 | -2,826 | -1,793 | +274 | 18.7% / 34.6% |
| random | 602 | 15,435 | 5.0% | +386 | +772 | +1,544 | -1,753 | -1,518 | -1,047 | 42.3% / 30.5% |

## Horizon 6 months: net contribution per 1,000 contacts, EUR

| list | churners per 1,000 | value at risk per 1,000 (EUR) | share of all value at risk | message, 5% | message, 10% | message, 20% | EUR 5 voucher, 5% | EUR 5 voucher, 10% | EUR 5 voucher, 20% | break-even win-back: EUR 5 / 10% voucher |
|---|---|---|---|---|---|---|---|---|---|---|
| expected lost value (model) | 555 | 107,270 | 22.7% | +2,682 | +5,363 | +10,727 | +318 | +2,861 | +7,947 | 4.4% / 13.0% |
| P(churn) only | 845 | 32,078 | 6.8% | +802 | +1,604 | +3,208 | -184 | +407 | +1,588 | 6.6% / 4.2% |
| recency | 599 | 27,635 | 5.8% | +691 | +1,382 | +2,763 | -1,463 | -921 | +161 | 18.5% / 15.2% |
| top trailing spend | 65 | 41,796 | 8.8% | +1,045 | +2,090 | +4,180 | -3,647 | -2,618 | -561 | 22.7% / 42.7% |
| random | 354 | 23,506 | 5.0% | +588 | +1,175 | +2,351 | -2,729 | -2,229 | -1,231 | 32.3% / 25.2% |

