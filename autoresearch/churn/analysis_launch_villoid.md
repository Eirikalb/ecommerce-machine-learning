# C74: launch-audience targeting (Villoid replica)

1200 launches (6 28-day windows, up to 200 each); 10,880 active customers per window; 1,998 first-14-day buyers among them (1.7 per launch). A random top 100 would hold 0.92% of the buyers.

| ranker | hit rate, top 100 | hit rate, top 500 | share of the launch's buyers in the top 100 | share of the launch's buyers in the top 500 |
|---|---|---|---|---|
| department's frequent buyers | 0.23% | 0.10% | 13.9% | 30.2% |
| department, last 90 days | 0.19% | 0.09% | 11.7% | 27.1% |
| product-type buyers | 0.16% | 0.08% | 9.8% | 25.1% |
| CLIP taste | 0.07% | 0.05% | 4.3% | 14.9% |
| learned re-ranker | 0.12% | 0.08% | 7.1% | 25.0% |

# C75: does a launch email pay?

Units in a launch's first 3 days (all customers; the early-winner signal): median 1, mean 1.4; 73% of launches sell one unit or none in that time.

Email to the top N of the learned ranker on launch day; the lift raises their purchase probability by 10% or 20% relative. Extra early units = lift × the audience's own buyers. Noise of the 3-day count = 1/√n (median over launches that sold in days 1–3).

| email audience | lift | extra buyers in 14 days per launch | as a share of the launch's 14-day buyers | extra units in days 1–3 per launch | 3-day count noise: before → after |
|---|---|---|---|---|---|
| top 100 | 10% | 0.01 | 0.7% | 0.01 | 1.000 → 1.000 |
| top 100 | 20% | 0.02 | 1.4% | 0.02 | 1.000 → 1.000 |
| top 500 | 10% | 0.04 | 2.5% | 0.03 | 1.000 → 1.000 |
| top 500 | 20% | 0.08 | 5.0% | 0.05 | 1.000 → 1.000 |
