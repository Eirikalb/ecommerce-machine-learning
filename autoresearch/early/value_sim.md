# E100: margin with units valued by the churn loop's lookup (Villoid replica, seed 0, 7 windows)

| lead time | valuation | naive | model | gain (points) | windows model ahead |
|---|---|---|---|---|---|
| 2 weeks | flat (every unit = 1) | 47.8% | 51.1% | +3.3 | 7/7 |
| 2 weeks | lookup: margin x (1 + new-customer share) | 49.4% | 52.2% | +2.8 | 7/7 |
| 4 weeks | flat (every unit = 1) | 47.8% | 50.6% | +2.8 | 7/7 |
| 4 weeks | lookup: margin x (1 + new-customer share) | 49.4% | 51.8% | +2.4 | 7/7 |

Stock share by product group (2-week reorders), model minus naive:

| product group | naive share | model share | shift (points) |
|---|---|---|---|
| Garment Upper body | 36.8% | 37.8% | +0.9 |
| Garment Lower body | 19.6% | 19.8% | +0.2 |
| Unknown | 0.2% | 0.2% | +0.0 |
| Shoes | 2.2% | 2.2% | +0.0 |
| Bags | 0.0% | 0.0% | +0.0 |
| Interior textile | 0.0% | 0.0% | +0.0 |
| Swimwear | 10.6% | 10.6% | -0.0 |
| Accessories | 2.3% | 2.3% | -0.0 |
| Nightwear | 1.5% | 1.4% | -0.0 |
| Socks & Tights | 0.1% | 0.1% | -0.0 |
| Underwear | 8.3% | 8.2% | -0.1 |
| Garment Full body | 18.2% | 17.2% | -1.0 |
