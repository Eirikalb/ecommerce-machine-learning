# C78: segment playbook (Villoid replica)

Per 1,000 customers of the segment, contacting all of them; gross margin 50%; message win-back 5% / 10%, €5 voucher win-back 10% / 20% (assumed twice a message's), redeemed by everyone who buys. Holdout: per arm, to detect a 10% win-back on the churn rate; waves = how many waves of the segment (both arms) that takes.

| segment | customers per wave | churn | value at risk per churner | message, 5% / 10% | €5 voucher, 10% / 20% | voucher break-even | holdout per arm (10% win-back) | waves |
|---|---|---|---|---|---|---|---|---|
| new | 1,816 | 84% | €16 | +€331 / +€663 | -543 / -302 | 33% | 348 | 0.4 |
| one-off | 1,900 | 88% | €14 | +€301 / +€602 | -454 / -291 | 38% | 281 | 0.3 |
| loyal, full price | 1,633 | 37% | €73 | +€669 / +€1,338 | -2,004 / -850 | 27% | 2,627 | 3.2 |
| loyal, deal-seeking | 872 | 35% | €55 | +€483 / +€965 | -2,462 / -1,672 | 41% | 2,847 | 6.5 |
| occasional, lapsing | 2,561 | 73% | €24 | +€445 / +€891 | -806 / -283 | 25% | 611 | 0.5 |
| occasional, active | 2,098 | 66% | €32 | +€536 / +€1,071 | -960 / -219 | 23% | 840 | 0.8 |
