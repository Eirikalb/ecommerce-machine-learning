# The buyer's daily sheet (E59)

One command gives every product launched in the last three days, ranked within its department:

```bash
/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python autoresearch/early/buyer_sheet.py 2020-06-20 autoresearch/early/sheets/buyer_sheet_2020-06-20.csv --calib <diag dump dir>
```

It takes 2–3 minutes. `--calib` points to `diag_dump.py` outputs used to calibrate P(winner), leaving out the
period that contains the date. Samples: `sheets/buyer_sheet_2019-10-20.csv` (235 launches, 90 departments) and
`sheets/buyer_sheet_2020-06-20.csv` (224 launches, 95 departments).

## Columns

| Column | Meaning |
|---|---|
| `product`, `department`, `colour`, `photo` | what it is; `photo` is the local image path (blank if no photo) |
| `launched`, `days_of_sales`, `units_so_far` | first sale and the sales seen so far (1–3 days) |
| `p_winner` | calibrated chance of ending in the department's top 10% by weeks 2–8 units (isotonic, E60; 0.10 = average) |
| `p10`, `p50`, `p90` | weeks 2–8 units: 8 in 10 products land between P10 and P90 (calibrated as in E30) |
| `target_stock` | weeks 2–8 stock at critical ratio 0.6 (a lost sale costs 1.5× a leftover); reorder = target − stock on hand |
| `top_reasons` | the 3 things that most set it apart from the department's other recent launches (+ up, − down) |

## Sample (Blouse department, 18–20 October 2019)

| Product | Colour | Days | Units so far | P(winner) | P10 / P50 / P90 | Target stock | Top reasons |
|---|---|---|---|---|---|---|---|
| Paula | Dark Green | 3 | 10 | 0.41 | 148 / 505 / 826 | 557 | + share bought online; + sales vs similar launches; + colour |
| Despacito | Greenish Khaki | 3 | 86 | 0.12 | 120 / 648 / 1178 | 729 | − share bought online; + sales vs similar launches; + photo |
| Julie | Light Beige | 3 | 9 | 0.12 | 203 / 629 / 1067 | 699 | + share bought online; + photo; − units last day |
| Stairway blouse | Light Beige | 1 | 2 | 0.11 | 68 / 351 / 682 | 400 | − share bought online; + photo; − launch weekday |

## How to read it

- **Sort by `p_winner` within a department and look at the top few first.** A value of 0.4 means four times the
  department average. The flag is a ranking to act on (reorders, placement), not a promise: E24 found about one in
  four top-10% flags is a winner.
- **Use `target_stock` for reorders,** and compare it with stock on hand (not in this data).
- **P(winner) and P50 come from different models.** P(winner) ranks the main forecast against the department's
  recent launches; P50 is an absolute unit forecast from a separate quantile model. For styles launched in many
  colours they can disagree. "Despacito" (one of many colours of a long-running style) has a high P50 but an
  ordinary P(winner), because each colour's share of the style is small. Trust the rank for "which to look at",
  and the range for "how much".
- Limits: H&M public data, a 2-day decision, demand capped by H&M's own stock, and no sizes.
