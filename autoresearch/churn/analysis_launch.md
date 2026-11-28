# C74: launch-audience targeting (H&M)

1200 launches (6 28-day windows, up to 200 each); 716,582 active customers per window; 35,672 first-14-day buyers among them (29.7 per launch). A random top 1,000 would hold 0.14% of the buyers.

| ranker | hit rate, top 1,000 | hit rate, top 5,000 | share of the launch's buyers in the top 1,000 | share of the launch's buyers in the top 5,000 |
|---|---|---|---|---|
| department's frequent buyers | 0.14% | 0.07% | 4.7% | 12.0% |
| department, last 90 days | 0.10% | 0.06% | 3.4% | 9.9% |
| product-type buyers | 0.09% | 0.05% | 3.2% | 9.0% |
| CLIP taste | 0.03% | 0.02% | 1.0% | 3.7% |
| learned re-ranker | 0.14% | 0.08% | 4.8% | 13.6% |

# C75: does a launch email pay?

Units in a launch's first 3 days (all customers; the early-winner signal): median 3, mean 8.3; 32% of launches sell one unit or none in that time.

Email to the top N of the learned ranker on launch day; the lift raises their purchase probability by 10% or 20% relative. Extra early units = lift × the audience's own buyers. Noise of the 3-day count = 1/√n (median over launches that sold in days 1–3).

| email audience | lift | extra buyers in 14 days per launch | as a share of the launch's 14-day buyers | extra units in days 1–3 per launch | 3-day count noise: before → after |
|---|---|---|---|---|---|
| top 1,000 | 10% | 0.14 | 0.5% | 0.04 | 0.577 → 0.577 |
| top 1,000 | 20% | 0.28 | 1.0% | 0.08 | 0.577 → 0.577 |
| top 5,000 | 10% | 0.40 | 1.4% | 0.10 | 0.577 → 0.577 |
| top 5,000 | 20% | 0.81 | 2.7% | 0.21 | 0.577 → 0.577 |
