# E108: the E47 stock gain under three weekly demand shapes (full H&M, W=0 = v_both, 1 samples x 7 windows)

Weekly profile of weeks 2-8 units (share by life week, all scored launches): week 2 17%, week 3 16%, week 4 15%, week 5 14%, week 6 13%, week 7 13%, week 8 12%

| valuation | shape | lead time | naive 90% | model 70% | gain at E47 shares | best naive share | best model share | gain at best shares |
|---|---|---|---|---|---|---|---|---|
| flat | even | 2 weeks | 57.3% | 63.4% | +6.1 (+6.1 to +6.1) | 70% | 60% | +5.2 (+5.2 to +5.2) |
| flat | even | 4 weeks | 57.3% | 62.2% | +4.9 (+4.9 to +4.9) | 80% | 80% | +4.8 (+4.8 to +4.8) |
| flat | dept | 2 weeks | 57.3% | 63.3% | +6.0 (+6.0 to +6.0) | 80% | 70% | +5.2 (+5.2 to +5.2) |
| flat | dept | 4 weeks | 57.2% | 61.3% | +4.0 (+4.0 to +4.0) | 80% | 80% | +4.7 (+4.7 to +4.7) |
| flat | own | 2 weeks | 57.3% | 62.8% | +5.5 (+5.5 to +5.5) | 80% | 70% | +4.9 (+4.9 to +4.9) |
| flat | own | 4 weeks | 56.9% | 59.3% | +2.4 (+2.4 to +2.4) | 90% | 90% | +4.4 (+4.4 to +4.4) |
| lookup | even | 2 weeks | 58.5% | 64.2% | +5.7 (+5.7 to +5.7) | 70% | 60% | +4.9 (+4.9 to +4.9) |
| lookup | even | 4 weeks | 58.4% | 63.1% | +4.7 (+4.7 to +4.7) | 80% | 80% | +4.5 (+4.5 to +4.5) |
| lookup | dept | 2 weeks | 58.5% | 64.1% | +5.7 (+5.7 to +5.7) | 70% | 70% | +4.8 (+4.8 to +4.8) |
| lookup | dept | 4 weeks | 58.4% | 62.2% | +3.8 (+3.8 to +3.8) | 80% | 80% | +4.4 (+4.4 to +4.4) |
| lookup | own | 2 weeks | 58.4% | 63.7% | +5.2 (+5.2 to +5.2) | 80% | 70% | +4.6 (+4.6 to +4.6) |
| lookup | own | 4 weeks | 58.1% | 60.2% | +2.2 (+2.2 to +2.2) | 90% | 90% | +4.1 (+4.1 to +4.1) |

Model margin by pre-buy share (flat, 2-week reorders), mean of samples:

| shape | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|
| even | 63.4% | 63.5% | 63.4% | 63.0% | 61.8% | 59.3% |
| dept | 63.1% | 63.3% | 63.3% | 62.9% | 61.8% | 59.3% |
| own | 61.7% | 62.4% | 62.8% | 62.7% | 61.8% | 59.3% |
