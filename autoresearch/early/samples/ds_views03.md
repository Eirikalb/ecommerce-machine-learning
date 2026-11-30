# Drop-ship / consignment mix (E52 set-up) on the Villoid replica (1 samples x 7 windows)

Gain = model minus naive, points of margin (% of max); range = min-max of the per-sample 7-window means; windows = model ahead, out of all sample-windows. Non-drop-ship departments: pre-buy f, 4-week reorders.

| valuation | demand shape | pre-buy f (other departments) | 0% drop-ship | 20% drop-ship | 40% drop-ship | 60% drop-ship | 100% drop-ship |
|---|---|---|---|---|---|---|---|
| flat | even | 90% | +3.6 (+3.6 to +3.6), 7/7 | +4.2 (+4.2 to +4.2), 7/7 | +4.9 (+4.9 to +4.9), 7/7 | +5.8 (+5.8 to +5.8), 7/7 | +7.0 (+7.0 to +7.0), 7/7 |
| flat | even | 100% | +2.2 (+2.2 to +2.2), 7/7 | +3.0 (+3.0 to +3.0), 7/7 | +4.0 (+4.0 to +4.0), 7/7 | +5.2 (+5.2 to +5.2), 7/7 | +7.0 (+7.0 to +7.0), 7/7 |
| flat | own | 90% | +3.1 (+3.1 to +3.1), 7/7 | +3.8 (+3.8 to +3.8), 7/7 | +4.5 (+4.5 to +4.5), 7/7 | +5.5 (+5.5 to +5.5), 7/7 | +7.0 (+7.0 to +7.0), 7/7 |
| flat | own | 100% | +2.2 (+2.2 to +2.2), 7/7 | +3.0 (+3.0 to +3.0), 7/7 | +4.0 (+4.0 to +4.0), 7/7 | +5.2 (+5.2 to +5.2), 7/7 | +7.0 (+7.0 to +7.0), 7/7 |
| lookup | even | 90% | +3.2 (+3.2 to +3.2), 7/7 | +3.6 (+3.6 to +3.6), 7/7 | +4.3 (+4.3 to +4.3), 7/7 | +5.0 (+5.0 to +5.0), 7/7 | +6.2 (+6.2 to +6.2), 7/7 |
| lookup | even | 100% | +1.9 (+1.9 to +1.9), 7/7 | +2.5 (+2.5 to +2.5), 7/7 | +3.5 (+3.5 to +3.5), 7/7 | +4.5 (+4.5 to +4.5), 7/7 | +6.2 (+6.2 to +6.2), 7/7 |
| lookup | own | 90% | +2.6 (+2.6 to +2.6), 7/7 | +3.2 (+3.2 to +3.2), 7/7 | +4.0 (+4.0 to +4.0), 7/7 | +4.8 (+4.8 to +4.8), 7/7 | +6.2 (+6.2 to +6.2), 7/7 |
| lookup | own | 100% | +1.9 (+1.9 to +1.9), 7/7 | +2.5 (+2.5 to +2.5), 7/7 | +3.5 (+3.5 to +3.5), 7/7 | +4.5 (+4.5 to +4.5), 7/7 | +6.2 (+6.2 to +6.2), 7/7 |

Margin levels (flat, own weekly sales, f = 100%), mean of samples:

| rule | 0% | 20% | 40% | 60% | 100% |
|---|---|---|---|---|---|
| naive | 47.6% | 48.6% | 49.4% | 50.4% | 52.6% |
| model | 49.8% | 51.6% | 53.4% | 55.5% | 59.6% |
