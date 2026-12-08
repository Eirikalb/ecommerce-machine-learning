"""Chart for rebuy_weekly.py: returning buyers per week and two one-week-ahead forecasts, from the saved TSVs.
Usage: .venv/bin/python -I autoresearch/hm/rebuy_weekly_chart.py"""
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rebuy_weekly_out")
weekly = pd.read_csv(os.path.join(OUT, "weekly.tsv"), sep="\t", parse_dates=["week"]).set_index("week")
S = pd.read_csv(os.path.join(OUT, "scores.tsv"), sep="\t", parse_dates=["week"]).set_index("week")
weekly = weekly[weekly.index >= "2019-06-05"]

plt.rcParams.update({"font.family": "Helvetica", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555555", "axes.labelcolor": "#555555", "xtick.color": "#555555",
                     "ytick.color": "#555555", "legend.frameon": False, "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(8, 3.6))
for start, end, label in (("2019-11-27", "2019-12-04", "Black Friday"), ("2020-03-18", "2020-05-13", "Lockdown"),
                          ("2020-06-17", "2020-07-01", "June peak")):
    s, e = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=7)
    ax.axvspan(s, e, color="#F1F3F6", lw=0, zorder=0)
    ax.text(s + (e - s) / 2, 123, label, ha="center", va="bottom", fontsize=8, color="#555555")
ax.plot(weekly.index, weekly["returning"] / 1000, color="#1E1E1E", lw=1.5, label="Actual", zorder=3)
ax.plot(S.index, S["naive"] / 1000, color="#E07B39", lw=1.1, ls="--", label="Forecast: last week's count", zorder=2)
ax.plot(S.index, S["model_seasonal"] / 1000, color="#1F5FBF", lw=1.3,
        label="Forecast: customer model x last year's seasonal ratio", zorder=2)
ax.set_ylim(30, 130)
ax.set_ylabel("Previous customers buying that week (thousands)")
ax.yaxis.grid(True, color="#E6E8EB", lw=0.6)
ax.set_axisbelow(True)
ax.legend(loc="upper center", fontsize=8, ncol=3, bbox_to_anchor=(0.5, -0.1))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "chart.svg"))
fig.savefig(os.path.join(OUT, "chart.png"), dpi=200)
print("wrote", os.path.join(OUT, "chart.svg"))
