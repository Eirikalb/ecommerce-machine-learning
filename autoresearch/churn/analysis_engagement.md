# C101 (SIMULATION): the value of email and app engagement data, Villoid replica

*A synthetic engagement score built from the true 56-day outcome plus noise, with correlation r. It prices data Villoid could collect; real engagement data's correlation with returning is unknown until measured.*

| engagement signal | PR-AUC | ROC-AUC | 5% list reaches | 10% list reaches | 5% list, per 1,000 contacts: message at 5% / 10% / 20% win-back | €5 voucher break-even win-back |
|---|---|---|---|---|---|---|
| none (the model as it is) | 0.852 | 0.759 | 20.5% | 33.0% | +€1.9k / +€3.7k / +€7.5k | 6.0% |
| r = 0.2 | 0.866 | 0.779 | 21.6% | 34.0% | +€2.0k / +€3.9k / +€7.9k | 5.2% |
| r = 0.4 | 0.904 | 0.833 | 23.3% | 36.0% | +€2.1k / +€4.3k / +€8.5k | 3.9% |
| r = 0.6 | 0.949 | 0.907 | 26.6% | 40.4% | +€2.4k / +€4.9k / +€9.7k | 2.2% |

- r = 0.2: PR-AUC +0.015, 5% reach +1.1 points, message at 10% win-back +0.2k per 1,000 contacts
- r = 0.4: PR-AUC +0.053, 5% reach +2.8 points, message at 10% win-back +0.5k per 1,000 contacts
- r = 0.6: PR-AUC +0.097, 5% reach +6.1 points, message at 10% win-back +1.1k per 1,000 contacts
