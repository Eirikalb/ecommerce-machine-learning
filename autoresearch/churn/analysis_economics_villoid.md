# C18: contribution saved per 1,000 contacts (list = top 5% of the base; Villoid replica, 544 contacts per wave)

Assumptions: gross margin 50% on recovered spend; prices at a fixed scale of EUR 409 per data unit (= 4,704 NOK at 11.5 NOK/EUR; mean basket EUR 49). Value at risk = trailing-180-day spend × horizon/180 of the listed customers who churned. Win-back rate = share of contacted would-be churners kept by the contact; it must be measured with a holdout. Three offers: a message with no incentive (cost ~0), a fixed EUR 5 voucher and a 10%-of-one-basket voucher; a voucher is redeemed by every listed customer who buys, i.e. all non-churners (who would have bought anyway) and the won-back churners. Means over the test windows (56 days: 6 windows; 6 months: 4).

## Horizon 56 days: net contribution per 1,000 contacts, EUR

| list | churners per 1,000 | value at risk per 1,000 (EUR) | share of all value at risk | message, 5% | message, 10% | message, 20% | EUR 5 voucher, 5% | EUR 5 voucher, 10% | EUR 5 voucher, 20% | break-even win-back: EUR 5 / 10% voucher |
|---|---|---|---|---|---|---|---|---|---|---|
| expected lost value (model) | 587 | 74,758 | 20.5% | +1,869 | +3,738 | +7,476 | -341 | +1,381 | +4,825 | 6.0% / 22.8% |
| P(churn) only | 929 | 9,407 | 2.6% | +235 | +470 | +941 | -351 | -348 | -342 | 616.0% / 12.6% |
| recency | 829 | 13,148 | 3.6% | +329 | +657 | +1,315 | -734 | -612 | -370 | 35.2% / 27.9% |
| top trailing spend | 273 | 54,187 | 14.9% | +1,355 | +2,709 | +5,419 | -2,346 | -1,060 | +1,512 | 14.1% / 31.5% |
| random | 679 | 18,785 | 5.2% | +470 | +939 | +1,879 | -1,304 | -1,004 | -404 | 26.7% / 28.0% |

## Holdout size for measuring the win-back (value-ranked 5% list)

List churn rate 58.7%; two-sided 5% test, 80% power; customers per arm (treated and holdout).

| win-back rate | churn rate treated | per arm, on the churn rate | per arm, on 56-day spend |
|---|---|---|---|
| 5% | 55.8% | 4,450 | 16,672 |
| 10% | 52.9% | 1,118 | 4,168 |
| 20% | 47.0% | 280 | 1,042 |

The spend test needs far more customers than the churn-rate test: spend is very spread out. Measure the win-back on the churn rate, then convert to money with the list's value at risk.
