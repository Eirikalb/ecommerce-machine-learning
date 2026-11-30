# E108: the E47 stock gain under three weekly demand shapes (Villoid replica, 5 samples x 7 windows)

Weekly profile of weeks 2-8 units (share by life week, all scored launches): week 2 21%, week 3 17%, week 4 15%, week 5 13%, week 6 12%, week 7 11%, week 8 10%

| valuation | shape | lead time | naive 90% | model 70% | gain at E47 shares | best naive share | best model share | gain at best shares |
|---|---|---|---|---|---|---|---|---|
| flat | even | 2 weeks | 47.7% | 50.9% | +3.3 (+3.1 to +3.4) | 80% | 70% | +3.1 (+2.9 to +3.3) |
| flat | even | 4 weeks | 47.7% | 50.5% | +2.8 (+2.6 to +3.0) | 80% | 80% | +3.0 (+2.9 to +3.2) |
| flat | dept | 2 weeks | 47.7% | 50.9% | +3.2 (+3.1 to +3.4) | 80% | 80% | +3.1 (+2.9 to +3.3) |
| flat | dept | 4 weeks | 47.7% | 49.3% | +1.7 (+1.5 to +1.8) | 90% | 90% | +2.9 (+2.8 to +3.1) |
| flat | own | 2 weeks | 47.5% | 49.4% | +2.0 (+1.8 to +2.1) | 90% | 90% | +2.8 (+2.7 to +3.0) |
| flat | own | 4 weeks | 46.7% | 45.5% | -1.2 (-1.4 to -1.1) | 100% | 100% | +2.2 (+2.2 to +2.3) |
| lookup | even | 2 weeks | 49.2% | 52.1% | +2.9 (+2.8 to +3.2) | 80% | 80% | +2.8 (+2.6 to +3.1) |
| lookup | even | 4 weeks | 49.2% | 51.7% | +2.5 (+2.4 to +2.8) | 80% | 80% | +2.7 (+2.6 to +3.0) |
| lookup | dept | 2 weeks | 49.2% | 52.1% | +2.9 (+2.7 to +3.1) | 80% | 80% | +2.8 (+2.6 to +3.1) |
| lookup | dept | 4 weeks | 49.2% | 50.6% | +1.5 (+1.2 to +1.7) | 90% | 90% | +2.6 (+2.5 to +2.9) |
| lookup | own | 2 weeks | 49.0% | 50.7% | +1.7 (+1.5 to +1.9) | 90% | 90% | +2.6 (+2.4 to +2.8) |
| lookup | own | 4 weeks | 48.2% | 46.9% | -1.4 (-1.6 to -1.1) | 100% | 100% | +2.1 (+1.9 to +2.3) |

Model margin by pre-buy share (flat, 2-week reorders), mean of samples:

| shape | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|
| even | 50.8% | 50.9% | 50.9% | 50.9% | 50.6% | 49.6% |
| dept | 50.4% | 50.7% | 50.9% | 50.9% | 50.6% | 49.6% |
| own | 47.2% | 48.5% | 49.4% | 50.1% | 50.3% | 49.6% |

## E110: shape-aware reorder (post-arrival shortfall, point-in-time weekly profile)

Each rule at its best pre-buy share (chosen on the mean over samples). Windows: shape-aware ahead of the E47 model rule at their best shares, out of all sample-windows.

| valuation | shape | lead time | model gain | shape-aware gain | best share (model / shape-aware) | shape-aware minus model | windows |
|---|---|---|---|---|---|---|---|
| flat | even | 2 weeks | +3.1 (+2.9 to +3.3) | +3.0 (+2.8 to +3.2) | 70% / 80% | -0.10 (-0.15 to -0.03) | 10/35 |
| flat | even | 4 weeks | +3.0 (+2.9 to +3.2) | +2.9 (+2.6 to +3.1) | 80% / 80% | -0.15 (-0.21 to -0.11) | 4/35 |
| flat | dept | 2 weeks | +3.1 (+2.9 to +3.3) | +3.0 (+2.8 to +3.2) | 80% / 80% | -0.08 (-0.14 to -0.04) | 5/35 |
| flat | dept | 4 weeks | +2.9 (+2.8 to +3.1) | +2.8 (+2.7 to +3.0) | 90% / 90% | -0.08 (-0.12 to -0.05) | 4/35 |
| flat | own | 2 weeks | +2.8 (+2.7 to +3.0) | +2.8 (+2.7 to +3.0) | 90% / 90% | -0.01 (-0.04 to +0.01) | 14/35 |
| flat | own | 4 weeks | +2.2 (+2.2 to +2.3) | +2.2 (+2.2 to +2.3) | 100% / 100% | +0.00 (+0.00 to +0.00) | 0/35 |
| lookup | even | 2 weeks | +2.8 (+2.6 to +3.1) | +2.7 (+2.5 to +3.0) | 80% / 80% | -0.08 (-0.14 to -0.05) | 7/35 |
| lookup | even | 4 weeks | +2.7 (+2.6 to +3.0) | +2.6 (+2.4 to +2.9) | 80% / 80% | -0.14 (-0.19 to -0.10) | 4/35 |
| lookup | dept | 2 weeks | +2.8 (+2.6 to +3.1) | +2.7 (+2.5 to +3.0) | 80% / 80% | -0.08 (-0.14 to -0.05) | 7/35 |
| lookup | dept | 4 weeks | +2.6 (+2.5 to +2.9) | +2.6 (+2.4 to +2.8) | 90% / 90% | -0.07 (-0.10 to -0.03) | 5/35 |
| lookup | own | 2 weeks | +2.6 (+2.4 to +2.8) | +2.5 (+2.4 to +2.8) | 90% / 90% | -0.01 (-0.04 to +0.01) | 15/35 |
| lookup | own | 4 weeks | +2.1 (+1.9 to +2.3) | +2.1 (+1.9 to +2.3) | 100% / 100% | +0.00 (+0.00 to +0.00) | 0/35 |
