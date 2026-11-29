# C105: how much the Villoid figures depend on the 2% sample

5 disjoint 2% online samples of H&M's customers (salt 0 = the replica used so far). Each figure recomputed on each sample, the churn model refitted per sample; means over the six test dates.

| figure | sample 0 | sample 1 | sample 2 | sample 3 | sample 4 | mean | min – max | range / mean |
|---|---|---|---|---|---|---|---|---|
| transactions | 445,417 | 440,994 | 454,489 | 453,227 | 449,365 | 448,698 | 440,994 – 454,489 | 3% |
| customers | 22,252 | 22,188 | 22,118 | 22,200 | 22,155 | 22,183 | 22,118 – 22,252 | 1% |
| churn PR-AUC, model | 0.852 | 0.849 | 0.852 | 0.850 | 0.852 | 0.851 | 0.849 – 0.852 | 0% |
| churn PR-AUC, RFM | 0.814 | 0.813 | 0.810 | 0.812 | 0.816 | 0.813 | 0.810 – 0.816 | 1% |
| model minus RFM | +0.037 | +0.036 | +0.042 | +0.037 | +0.036 | +0.038 | +0.036 – +0.042 | 17% |
| 5% list reaches (value at risk) | 20.5% | 20.6% | 20.3% | 20.5% | 20.4% | 20.4% | 20.3% – 20.6% | 2% |
| 10% list reaches | 33.0% | 32.9% | 32.8% | 32.4% | 33.0% | 32.8% | 32.4% – 33.0% | 2% |
| message at 10% win-back, per 1,000 contacts (EUR) | €3,738 | €3,795 | €3,756 | €3,732 | €3,684 | €3,741 | €3,684 – €3,795 | 3% |
| EUR 5 voucher break-even win-back | 6.0% | 5.9% | 6.0% | 6.2% | 6.2% | 6.1% | 5.9% – 6.2% | 5% |
| segment new: message at 10%, per 1,000 (EUR) | €665 | €666 | €663 | €666 | €636 | €659 | €636 – €666 | 5% |
| segment new: voucher break-even | 32% | 33% | 33% | 33% | 36% | 33% | 32% – 36% | 13% |
| segment one-off: message at 10%, per 1,000 (EUR) | €605 | €586 | €614 | €602 | €585 | €598 | €585 – €614 | 5% |
| segment one-off: voucher break-even | 37% | 41% | 35% | 38% | 41% | 38% | 35% – 41% | 17% |
| segment loyal, full price: message at 10%, per 1,000 (EUR) | €1,349 | €1,360 | €1,399 | €1,296 | €1,333 | €1,347 | €1,296 – €1,399 | 8% |
| segment loyal, full price: voucher break-even | 27% | 27% | 26% | 29% | 27% | 27% | 26% – 29% | 10% |
| segment loyal, deal-seeking: message at 10%, per 1,000 (EUR) | €960 | €1,054 | €1,000 | €977 | €1,031 | €1,004 | €960 – €1,054 | 9% |
| segment loyal, deal-seeking: voucher break-even | 41% | 36% | 39% | 40% | 38% | 39% | 36% – 41% | 13% |
| segment occasional, lapsing: message at 10%, per 1,000 (EUR) | €897 | €898 | €903 | €909 | €896 | €901 | €896 – €909 | 1% |
| segment occasional, lapsing: voucher break-even | 25% | 25% | 24% | 24% | 25% | 25% | 24% – 25% | 4% |
| segment occasional, active: message at 10%, per 1,000 (EUR) | €1,071 | €1,062 | €1,057 | €1,073 | €1,037 | €1,060 | €1,037 – €1,073 | 3% |
| segment occasional, active: voucher break-even | 23% | 23% | 23% | 23% | 24% | 23% | 23% – 24% | 6% |
| 12-month spend per online customer, mean (EUR) | €164 | €161 | €165 | €166 | €165 | €164 | €161 – €166 | 3% |
| 12-month spend, median (EUR) | €73 | €74 | €74 | €73 | €72 | €73 | €72 – €74 | 2% |
| 12-month spend, top 10% mean (EUR) | €778 | €755 | €786 | €781 | €802 | €781 | €755 – €802 | 6% |
| top 10% share of revenue | 47.4% | 46.8% | 47.6% | 47.2% | 48.5% | 47.5% | 46.8% – 48.5% | 4% |
| 2019 Q1 cohort: 12-month margin per new customer (NOK) | 930 | 867 | 887 | 894 | 899 | 895 | 867 – 930 | 7% |
| 2019 Q1 cohort: payback month at 400 NOK | 2 | 3 | 2 | 3 | 3 | 3 | 2 – 3 | 38% |
| 2019 Q3 cohort: 12-month margin per new customer (NOK) | 613 | 635 | 668 | 646 | 593 | 631 | 593 – 668 | 12% |
| 2019 Q3 cohort: payback month at 400 NOK | 5 | 5 | 4 | 5 | 6 | 5 | 4 – 6 | 40% |
| bidding lift, day 0 (constant CPA) | 1.58× | 1.54× | 1.59× | 1.63× | 1.51× | 1.57× | 1.51× – 1.63× | 7% |
| bidding lift, day 7 (constant CPA) | 1.68× | 1.63× | 1.66× | 1.71× | 1.59× | 1.65× | 1.59× – 1.71× | 8% |
| bidding lift, day 7 (diminishing returns) | 1.29× | 1.27× | 1.28× | 1.29× | 1.26× | 1.28× | 1.26× – 1.29× | 3% |
| C93 12-month spend at 2019-09-24, top 10% (EUR) | €1,075 | €1,059 | €1,120 | €1,092 | €1,090 | €1,087 | €1,059 – €1,120 | 6% |
| C93 12-month spend at 2019-09-24, middle (EUR) | €111 | €112 | €117 | €113 | €112 | €113 | €111 – €117 | 5% |
| C93 12-month spend at 2019-09-24, lapsed (EUR) | €112 | €111 | €111 | €108 | €107 | €110 | €107 – €112 | 4% |
| simulated engagement r = 0.4: PR-AUC gain | +0.053 | +0.051 | +0.050 | +0.053 | +0.049 | +0.051 | +0.049 – +0.053 | 9% |
| simulated engagement r = 0.4: message at 10%, gain per 1,000 (EUR) | €+513 | €+411 | €+537 | €+520 | €+552 | €+507 | €+411 – €+552 | 28% |
| simulated engagement r = 0.4: voucher break-even | 3.9% | 4.2% | 3.8% | 4.0% | 3.9% | 4.0% | 3.8% – 4.2% | 9% |
| simulated uplift (mid-risk): today's list per 1,000 (EUR) | €2,095 | €2,121 | €2,180 | €2,159 | €2,110 | €2,133 | €2,095 – €2,180 | 4% |
| simulated uplift (mid-risk): best model on risk and value minus today's list (EUR) | €326 | €305 | €339 | €313 | €304 | €317 | €304 – €339 | 11% |
| simulated uplift (sleeping dogs): today's list per 1,000 (EUR) | €1,968 | €2,003 | €2,025 | €1,986 | €1,929 | €1,982 | €1,929 – €2,025 | 5% |
| simulated uplift (sleeping dogs): best model on risk and value minus today's list (EUR) | €205 | €194 | €221 | €199 | €209 | €206 | €194 – €221 | 13% |
| cross-sell: second item in top 5, blend | 9.6% | 9.6% | 9.1% | 9.1% | 9.2% | 9.3% | 9.1% – 9.6% | 6% |
| cross-sell: second item in top 5, department best sellers | 2.7% | 3.1% | 2.6% | 3.0% | 2.5% | 2.8% | 2.5% – 3.1% | 21% |
| cross-sell slot, margin a year at 2% / EUR | €6,017 | €6,158 | €6,204 | €6,363 | €6,538 | €6,256 | €6,017 – €6,538 | 8% |
| cross-sell slot, margin a year at 5% / EUR | €15,042 | €15,396 | €15,509 | €15,909 | €16,345 | €15,640 | €15,042 – €16,345 | 8% |
