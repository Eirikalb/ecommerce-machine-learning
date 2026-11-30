# C112: a year of retention waves, counted without double counting (Villoid replica)

52 weekly dates, 2019-08-06 .. 2020-07-28 (the last year whose 56-day outcomes are all in the data); the churn model refitted at every date on data before it (retention_pipeline.py's model). Each wave ranks the active base by expected lost value, suppresses anyone listed in either arm within the cap, takes the budget and holds out a persistent 10% (sha256 hash). Value at risk of a contacted customer = trailing-180-day spend / 180 per day over the wave's 56 days, if they bought nothing in them (economics.py). **Naive** adds the waves; **without overlap** counts each customer-day once (a later wave adds only the days no earlier counted window of the same customer covered); **fresh lists** is what multiplying an isolated, uncapped wave's figure by the number of waves gives. Samples: 0, 1, 2, 3, 4 (C104 replicas); means, min - max in brackets. Replica online revenue over the year: EUR 2,635,972 (mean of the samples).

| | 5% every 4 weeks, 28-day cap | 5% every 4 weeks, no cap (reference) | 5% every 8 weeks | 1.25% every week, 28-day cap | 10% every 4 weeks, 28-day cap (the uplift list) |
|---|---|---|---|---|---|
| waves in the year | 13 | 13 | 7 | 52 | 13 |
| contacts a year (treated) | 6,281 (6,191 - 6,350) | 6,277 (6,193 - 6,341) | 3,150 (3,103 - 3,191) | 6,314 (6,227 - 6,379) | 12,562 (12,444 - 12,693) |
| distinct customers contacted | 2,614 (2,559 - 2,659) | 1,755 (1,699 - 1,801) | 1,574 (1,536 - 1,615) | 1,936 (1,899 - 1,976) | 4,667 (4,623 - 4,712) |
| contacts per distinct customer | 2.40 | 3.58 | 2.16 | 3.26 | 2.69 |
| listed in the previous wave too | 0.0% (0.0% - 0.0%) | 66.9% (65.6% - 68.1%) | 52.6% (51.0% - 53.8%) | 0.0% (0.0% - 0.0%) | 0.0% (0.0% - 0.0%) |
| listings within 56 days of the same customer's previous one | 0.0% (0.0% - 0.0%) | 61.8% (60.7% - 63.0%) | 0.0% (0.0% - 0.0%) | 59.5% (58.6% - 60.5%) | 0.0% (0.0% - 0.0%) |
| value at risk a year, naive | EUR 390,648 (382,955 - 402,840) | EUR 476,395 (469,273 - 488,526) | EUR 239,926 (236,684 - 246,340) | EUR 455,496 (451,066 - 463,046) | EUR 604,067 (595,939 - 618,331) |
| value at risk a year, without overlap | EUR 390,648 (382,955 - 402,840) | EUR 358,947 (353,006 - 368,304) | EUR 239,926 (236,684 - 246,340) | EUR 383,755 (377,768 - 389,558) | EUR 604,067 (595,939 - 618,331) |
| overlap removed | 0.0% (0.0% - 0.0%) | 24.7% (24.2% - 25.4%) | 0.0% (0.0% - 0.0%) | 15.8% (15.3% - 16.2%) | 0.0% (0.0% - 0.0%) |
| value at risk a year, fresh lists x waves | EUR 476,395 (469,273 - 488,526) | EUR 476,395 (469,273 - 488,526) | EUR 239,926 (236,684 - 246,340) | EUR 698,743 (665,714 - 741,560) | EUR 762,748 (748,825 - 782,109) |
| value at risk per 1,000 contacts, without overlap | EUR 62,203 (60,336 - 63,902) | EUR 57,191 (56,107 - 58,276) | EUR 76,160 (75,139 - 77,638) | EUR 60,784 (59,497 - 62,090) | EUR 48,089 (46,950 - 49,156) |
| ... an isolated, uncapped wave | EUR 75,852 (73,936 - 77,495) | EUR 75,907 (74,006 - 77,298) | EUR 76,160 (75,139 - 77,638) | EUR 110,656 (104,360 - 116,818) | EUR 60,720 (59,491 - 62,176) |
| message margin a year at 5% win-back | EUR 9,766 (9,574 - 10,071) | EUR 8,974 (8,825 - 9,208) | EUR 5,998 (5,917 - 6,158) | EUR 9,594 (9,444 - 9,739) | EUR 15,102 (14,898 - 15,458) |
| ... share of annual online revenue | 0.37% (0.36% - 0.38%) | 0.34% (0.33% - 0.35%) | 0.23% (0.22% - 0.23%) | 0.36% (0.36% - 0.38%) | 0.57% (0.56% - 0.59%) |
| message margin a year at 10% win-back | EUR 19,532 (19,148 - 20,142) | EUR 17,947 (17,650 - 18,415) | EUR 11,996 (11,834 - 12,317) | EUR 19,188 (18,888 - 19,478) | EUR 30,203 (29,797 - 30,917) |
| ... share of annual online revenue | 0.74% (0.72% - 0.77%) | 0.68% (0.67% - 0.70%) | 0.46% (0.45% - 0.47%) | 0.73% (0.71% - 0.75%) | 1.15% (1.12% - 1.17%) |
| message margin a year at 20% win-back | EUR 39,065 (38,295 - 40,284) | EUR 35,895 (35,301 - 36,830) | EUR 23,993 (23,668 - 24,634) | EUR 38,375 (37,777 - 38,956) | EUR 60,407 (59,594 - 61,833) |
| ... share of annual online revenue | 1.48% (1.44% - 1.53%) | 1.36% (1.34% - 1.39%) | 0.91% (0.90% - 0.93%) | 1.46% (1.43% - 1.50%) | 2.29% (2.24% - 2.35%) |

**The "~7,000 contacts a year x EUR 3.7k per 1,000" figure** gives EUR 26,166. It counts the 10% holdout as contacts (about 540 listed per wave, 483 treated) and assumes every wave is as rich as an isolated one. Cadence (a) sends 6,281 contacts a year; at EUR 3.7k per 1,000 that would be EUR 23,479. Counted without overlap, the year brings EUR 19,532 at a 10% win-back (0.74% of online revenue): EUR 3,110 per 1,000 contacts, against EUR 3,793 for an isolated wave. The 28-day cap already removes the double counting (a customer can come back only after 8 weeks, when the previous window has ended); what it costs is depth: every other wave has to go further down the ranking. Without the cap (a0), 25% of the naive sum is the same customer-days counted twice, and the year reaches less (EUR 358,947 against EUR 390,648): the cap is worth keeping.

- **Every 8 weeks (b)** keeps each wave at full richness (EUR 76,160 per 1,000) but sends half the contacts: EUR 11,996 a year at 10%.
- **Weekly 1.25% (c)** reaches as much as (a) (EUR 19,188 at 10%) with the same volume, but 16% of its naive sum overlaps: the cap is 4 weeks and the window 8. Multiplying an isolated weekly list by 52 would overstate the year 1.8-fold.
- **Use per year:** a 5% list every 4 weeks with a 28-day cap brings 0.37% / 0.74% / 1.48% of online revenue in message margin at 5 / 10 / 20% win-back. Quote that, not waves x the isolated per-1,000 figure.

