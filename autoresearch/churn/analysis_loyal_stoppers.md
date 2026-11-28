# Loyal, high-spend customers who stop (>= 12 purchase days in the year, top 20% trailing spend)

| window | share of base | churn | AP model in segment | ROC model in segment |
|---|---|---|---|---|
| 2019-10-22 | 0.090 | 0.148 | 0.2508 | 0.6763 |
| 2019-12-17 | 0.089 | 0.169 | 0.2863 | 0.6772 |
| 2020-02-11 | 0.090 | 0.205 | 0.3187 | 0.6648 |
| 2020-04-07 | 0.085 | 0.204 | 0.3448 | 0.6879 |
| 2020-06-02 | 0.077 | 0.121 | 0.2213 | 0.6906 |
| 2020-07-28 | 0.075 | 0.140 | 0.2481 | 0.6894 |

## Candidate signals (pooled mean over windows)

Spearman with churn, with the residual (churn - p), median among stoppers vs stayers, and AP gain of a logistic stack [logit p, signal, signal missing] fitted on the previous window.

| signal | rho(churn) | rho(residual) | median stoppers | median stayers | AP gain (stack) |
|---|---|---|---|---|---|
| basket_items_shrink | -0.024 | +0.006 | 0.944 | 0.968 | +0.0000 |
| basket_spend_shrink | -0.025 | +0.003 | 0.960 | 0.986 | -0.0000 |
| visit_rate_ratio | -0.070 | +0.103 | 0.869 | 0.988 | +0.0002 |
| dept_breadth_ratio | -0.057 | +0.085 | 0.881 | 0.975 | -0.0000 |
| price_ratio | -0.025 | +0.014 | 0.997 | 1.016 | -0.0001 |
| channel_switch_abs | +0.032 | -0.073 | 0.128 | 0.111 | -0.0010 |
| to_online | -0.021 | +0.000 | 0.011 | 0.017 | -0.0003 |
| gap_trend_last3 | +0.018 | -0.042 | 0.950 | 0.915 | -0.0003 |
