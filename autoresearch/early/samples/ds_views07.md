# Drop-ship / consignment mix (E52 set-up) on the Villoid replica (1 samples x 7 windows)

Gain = model minus naive, points of margin (% of max); range = min-max of the per-sample 7-window means; windows = model ahead, out of all sample-windows. Non-drop-ship departments: pre-buy f, 4-week reorders.

| valuation | demand shape | pre-buy f (other departments) | 0% drop-ship | 20% drop-ship | 40% drop-ship | 60% drop-ship | 100% drop-ship |
|---|---|---|---|---|---|---|---|
| flat | even | 90% | +6.1 (+6.1 to +6.1), 7/7 | +7.8 (+7.8 to +7.8), 7/7 | +9.7 (+9.7 to +9.7), 7/7 | +11.8 (+11.8 to +11.8), 7/7 | +15.5 (+15.5 to +15.5), 7/7 |
| flat | even | 100% | +2.2 (+2.2 to +2.2), 7/7 | +4.6 (+4.6 to +4.6), 7/7 | +7.2 (+7.2 to +7.2), 7/7 | +10.1 (+10.1 to +10.1), 7/7 | +15.5 (+15.5 to +15.5), 7/7 |
| flat | own | 90% | +5.1 (+5.1 to +5.1), 7/7 | +7.0 (+7.0 to +7.0), 7/7 | +9.0 (+9.0 to +9.0), 7/7 | +11.3 (+11.3 to +11.3), 7/7 | +15.5 (+15.5 to +15.5), 7/7 |
| flat | own | 100% | +2.2 (+2.2 to +2.2), 7/7 | +4.6 (+4.6 to +4.6), 7/7 | +7.2 (+7.2 to +7.2), 7/7 | +10.1 (+10.1 to +10.1), 7/7 | +15.5 (+15.5 to +15.5), 7/7 |
| lookup | even | 90% | +5.6 (+5.6 to +5.6), 7/7 | +7.1 (+7.1 to +7.1), 7/7 | +9.0 (+9.0 to +9.0), 7/7 | +10.9 (+10.9 to +10.9), 7/7 | +14.7 (+14.7 to +14.7), 7/7 |
| lookup | even | 100% | +1.9 (+1.9 to +1.9), 7/7 | +4.0 (+4.0 to +4.0), 7/7 | +6.6 (+6.6 to +6.6), 7/7 | +9.4 (+9.4 to +9.4), 7/7 | +14.7 (+14.7 to +14.7), 7/7 |
| lookup | own | 90% | +4.6 (+4.6 to +4.6), 7/7 | +6.3 (+6.3 to +6.3), 7/7 | +8.4 (+8.4 to +8.4), 7/7 | +10.5 (+10.5 to +10.5), 7/7 | +14.7 (+14.7 to +14.7), 7/7 |
| lookup | own | 100% | +1.9 (+1.9 to +1.9), 7/7 | +4.0 (+4.0 to +4.0), 7/7 | +6.6 (+6.6 to +6.6), 7/7 | +9.4 (+9.4 to +9.4), 7/7 | +14.7 (+14.7 to +14.7), 7/7 |

Margin levels (flat, own weekly sales, f = 100%), mean of samples:

| rule | 0% | 20% | 40% | 60% | 100% |
|---|---|---|---|---|---|
| naive | 47.6% | 48.6% | 49.4% | 50.4% | 52.6% |
| model | 49.8% | 53.2% | 56.6% | 60.5% | 68.2% |
