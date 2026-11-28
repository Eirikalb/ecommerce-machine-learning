# C52: when to contact

1-in-5 customer sample; contact windows of 56 days from 2019-10-22, 2019-12-17, 2020-02-11, 2020-04-07, 2020-06-02. 'At risk' = no purchase in the 56 days after the contact; value at risk = trailing-180-day spend at the contact × 56/180, in EUR (one basket = EUR 40).

## A trigger at day X of silence (pooled over the windows)

| silence day X | contacts per 56 days, % of the active base | at risk (no purchase in the next 56 days) | value at risk per contact (EUR) | value at risk reached per 1,000 active customers (EUR) |
|---|---|---|---|---|
| 7 | 72.5% | 43.7% | 16.6 | 12,022 |
| 14 | 62.1% | 47.6% | 17.1 | 10,618 |
| 21 | 54.8% | 50.8% | 17.3 | 9,463 |
| 28 | 49.0% | 53.6% | 17.3 | 8,501 |
| 42 | 38.8% | 58.5% | 17.2 | 6,664 |
| 56 | 32.9% | 62.4% | 16.7 | 5,492 |
| 84 | 25.2% | 68.7% | 15.4 | 3,868 |
| 112 | 20.9% | 72.5% | 13.6 | 2,854 |
| 168 | 15.6% | 80.0% | 11.1 | 1,729 |

## Same number of contacts: silence trigger vs calendar wave vs personalised trigger

Policies with the same number of contacts in each window:
- **silence trigger**: every customer whose silence reaches X days;
- **calendar, churn model**: on day T, the top customers by the full churn model's expected lost value (P(churn) × trailing spend);
- **calendar, hazard model**: the same wave, ranked by the hazard model (8 purchase-history features) at each customer's current silence;
- **personalised, P(lapse)**: contact when the hazard model's P(no purchase in the next 56 days | silence) first reaches a threshold;
- **personalised, value**: contact when P(lapse | silence) × trailing spend first reaches a threshold.

| volume (= trigger day X) | contacts per 56 days, % of base | silence trigger: at risk / EUR per 1,000 active | calendar, churn model: at risk / EUR per 1,000 active | calendar, hazard model: at risk / EUR per 1,000 active | personalised, P(lapse): at risk / EUR per 1,000 active | personalised, value: at risk / EUR per 1,000 active |
|---|---|---|---|---|---|---|
| X = 28 | 49.0% | 53.6% / 8,501 | 54.7% / 12,313 | 53.3% / 12,146 | 56.9% / 8,072 | 40.5% / 10,762 |
| X = 56 | 32.9% | 62.4% / 5,492 | 54.3% / 10,191 | 52.7% / 10,032 | 66.5% / 4,585 | 40.4% / 8,999 |
| X = 84 | 25.2% | 68.7% / 3,868 | 54.4% / 8,832 | 52.6% / 8,660 | 71.6% / 3,131 | 40.8% / 7,856 |

Per window (X = 56 volume), EUR per 1,000 active: 2019-10-22 silence trigger 5,554, calendar, churn model 10,399, calendar, hazard model 10,252, personalised, P(lapse) 4,158, personalised, value 9,347; 2019-12-17 silence trigger 5,731, calendar, churn model 11,005, calendar, hazard model 10,818, personalised, P(lapse) 4,950, personalised, value 9,083; 2020-02-11 silence trigger 6,032, calendar, churn model 10,947, calendar, hazard model 10,848, personalised, P(lapse) 5,562, personalised, value 9,938; 2020-04-07 silence trigger 5,043, calendar, churn model 10,296, calendar, hazard model 10,123, personalised, P(lapse) 4,488, personalised, value 8,243; 2020-06-02 silence trigger 5,097, calendar, churn model 8,308, calendar, hazard model 8,117, personalised, P(lapse) 3,768, personalised, value 8,385
