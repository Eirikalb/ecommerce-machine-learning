# Drop-ship / consignment mix (E52 set-up) on the Villoid replica (5 samples x 7 windows)

Gain = model minus naive, points of margin (% of max); range = min-max of the per-sample 7-window means; windows = model ahead, out of all sample-windows. Non-drop-ship departments: pre-buy f, 4-week reorders.

| valuation | demand shape | pre-buy f (other departments) | 0% drop-ship | 20% drop-ship | 40% drop-ship | 60% drop-ship | 100% drop-ship |
|---|---|---|---|---|---|---|---|
| flat | even | 90% | +3.1 (+3.0 to +3.3), 35/35 | +3.6 (+3.3 to +4.0), 35/35 | +4.2 (+3.7 to +4.6), 35/35 | +4.8 (+4.6 to +5.0), 35/35 | +5.6 (+5.2 to +6.0), 35/35 |
| flat | even | 100% | +2.5 (+2.4 to +2.6), 34/35 | +3.1 (+2.7 to +3.5), 35/35 | +3.8 (+3.3 to +4.2), 35/35 | +4.5 (+4.3 to +4.7), 35/35 | +5.6 (+5.2 to +6.0), 35/35 |
| flat | own | 90% | +2.7 (+2.6 to +2.9), 35/35 | +3.3 (+2.9 to +3.7), 35/35 | +4.0 (+3.4 to +4.4), 35/35 | +4.6 (+4.4 to +4.8), 35/35 | +5.6 (+5.2 to +6.0), 35/35 |
| flat | own | 100% | +2.5 (+2.4 to +2.6), 34/35 | +3.1 (+2.7 to +3.5), 35/35 | +3.8 (+3.3 to +4.2), 35/35 | +4.5 (+4.3 to +4.7), 35/35 | +5.6 (+5.2 to +6.0), 35/35 |
| lookup | even | 90% | +2.8 (+2.7 to +3.0), 35/35 | +3.2 (+3.0 to +3.7), 35/35 | +3.8 (+3.3 to +4.3), 35/35 | +4.3 (+4.1 to +4.6), 35/35 | +5.0 (+4.7 to +5.3), 35/35 |
| lookup | even | 100% | +2.2 (+2.1 to +2.5), 35/35 | +2.8 (+2.5 to +3.3), 35/35 | +3.4 (+3.0 to +4.0), 35/35 | +4.1 (+3.9 to +4.4), 35/35 | +5.0 (+4.7 to +5.3), 35/35 |
| lookup | own | 90% | +2.4 (+2.3 to +2.7), 35/35 | +3.0 (+2.7 to +3.4), 35/35 | +3.6 (+3.1 to +4.1), 35/35 | +4.1 (+3.9 to +4.4), 35/35 | +5.0 (+4.7 to +5.3), 35/35 |
| lookup | own | 100% | +2.2 (+2.1 to +2.5), 35/35 | +2.8 (+2.5 to +3.3), 35/35 | +3.4 (+3.0 to +4.0), 35/35 | +4.1 (+3.9 to +4.4), 35/35 | +5.0 (+4.7 to +5.3), 35/35 |

Margin levels (flat, own weekly sales, f = 100%), mean of samples:

| rule | 0% | 20% | 40% | 60% | 100% |
|---|---|---|---|---|---|
| naive | 47.4% | 48.3% | 49.4% | 50.5% | 52.7% |
| model | 49.8% | 51.5% | 53.2% | 55.0% | 58.3% |
