"""Draw the report's charts as PDF (for LaTeX) and PNG (for the blog post).

Run from the repo root with the shared interpreter:
    .venv/bin/python autoresearch/report/make_figures.py

Sources:
- autoresearch/hm/results.tsv and results_v2.tsv: every logged experiment (commit times come from git).
- autoresearch/villoid_case/kaggle/hm_final_leaderboard.csv: the competition's final leaderboard.
- The remaining numbers are the ones on the recommender case page (autoresearch/villoid_case/recs.html).
"""

import csv
import re
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HM = ROOT / "autoresearch" / "hm"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

ACCENT = "#1F5FBF"
ACCENT_SOFT = "#8FB0E3"
MUTED = "#A3A8B0"
INK = "#1E1E1E"
INK2 = "#555555"
GRID = "#E6E8EB"

plt.rcParams.update({
    "font.family": "Helvetica",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK2,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

WIDTH = 6.3  # inches, the report's text width


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def xgrid(ax):
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- experiment log over time
def commit_time(h, cache={}):
    if h not in cache:
        out = subprocess.run(["git", "show", "-s", "--format=%ci", h], cwd=ROOT, capture_output=True, text=True)
        cache[h] = datetime.strptime(out.stdout.strip().splitlines()[0], "%Y-%m-%d %H:%M:%S %z")
    return cache[h]


def read_log(path, full_only):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["commit"] in ("-", ""):
                continue
            if full_only and r.get("mode") != "full":
                continue
            rows.append(r)
    return rows


def progress():
    # One scale for the whole run: the week of 16 September, which both harnesses scored. The first harness logged
    # only that week; the second logged each of its three weeks in the description ("weeks w1 w2 w3"), so we take w3.
    v1 = read_log(HM / "results.tsv", full_only=False)[1:]  # row 0 is the single-seed baseline; row 1 is its 3-seed mean
    v2 = read_log(HM / "results_v2.tsv", full_only=True)
    t0 = commit_time(v1[0]["commit"])
    hours = lambda r: (commit_time(r["commit"]) - t0).total_seconds() / 3600  # noqa: E731

    rows, by_map = [], {}
    for r in v1:
        rows.append((hours(r), float(r["map12"]), r["status"], r["commit"]))
    for r in v2:
        m = re.search(r"weeks ([\d.]+) ([\d.]+) ([\d.]+|-)", r["description"])
        if r["status"] == "budget" or float(r["map12"]) == 0:
            y = 0.0
        elif m:
            y = float(m.group(3))
            by_map[r["map12"]] = y
        else:  # "same score" rerun of an earlier configuration
            y = by_map[r["map12"]]
        rows.append((hours(r), y, r["status"], r["commit"]))
    v2_start = hours(v2[0])

    ylim = (0.028, 0.0428)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    kept_x, kept_y = [], []
    for x, y, st, _ in rows:
        if st == "budget" or y == 0:
            ax.plot(x, ylim[0], marker="x", color=MUTED, ms=4.5, mew=1.0, clip_on=False, zorder=3)
        elif st == "keep":
            ax.plot(x, y, "o", color=ACCENT, ms=4.0, mec="white", mew=0.6, zorder=4)
            kept_x.append(x)
            kept_y.append(y)
        else:
            ax.plot(x, y, "o", mfc="white", mec=MUTED, ms=3.8, mew=0.9, zorder=3)
    ax.step(kept_x + [kept_x[-1] + 0.6], kept_y + [kept_y[-1]], where="post", color=ACCENT, lw=1.3, zorder=2)

    ax.axvline(v2_start, color=INK2, lw=0.6, ls=(0, (2, 3)), zorder=1)
    top = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(0, 1.03, "First harness: kept on this week", fontsize=7.5, color=INK2, transform=top)
    ax.text(v2_start + 0.5, 1.03, "Second harness: kept on the mean of 2, 9 and 16 Sep", fontsize=7.5,
            color=INK2, transform=top)

    def note(commit, text, dx, dy):
        x, y = next((x, y) for x, y, _, c in rows if c == commit)
        ax.annotate(text, (x, y), xytext=(x + dx, y + dy), fontsize=7.5, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=3))

    note("0b4130e", "Two years of history", 2.5, -0.0022)
    note("969514f", "Other colours of the style", -4.0, 0.0024)
    note("be7ca20", "Sequence model", -9.0, 0.0012)
    note("8874889", "Week-ahead training", -13.5, 0.0006)
    note("98194a1", "Submitted to Kaggle", -1.0, -0.0024)

    ax.set_xlim(-0.8, 59)
    ax.set_ylim(*ylim)
    ax.set_yticks([0.028, 0.030, 0.032, 0.034, 0.036, 0.038, 0.040, 0.042])
    ax.set_ylabel("MAP@12, week of 16 September")
    ax.set_xlabel("Hours since the first run (Thursday 26 November, 23:20)")
    ygrid(ax)
    handles = [
        Line2D([], [], marker="o", color=ACCENT, ls="-", lw=1.3, ms=4.0, mec="white", label="Kept (line: the system so far)"),
        Line2D([], [], marker="o", mfc="white", mec=MUTED, ls="", ms=3.8, label="Reverted"),
        Line2D([], [], marker="x", color=MUTED, ls="", ms=4.5, label="Stopped before finishing"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5, handletextpad=0.4)
    save(fig, "progress")


# ---------------------------------------------------------------- baselines to final system
def ladder():
    R = [
        ("12 random items from last week", 0.00016, 0),
        ("Same 12 best sellers for everyone", 0.00736, 0),
        ("Best sellers in the customer's age band", 0.00874, 0),
        ("Own recent purchases, then best sellers", 0.02459, 0),
        ("The same, with bought-together items", 0.02562, 0),
        ("First two-stage system", 0.036045, 1),
        ("Final system", 0.040847, 2),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.35))
    ys = range(len(R))[::-1]
    for y, (lab, v, k) in zip(ys, R):
        ax.barh(y, v, height=0.62, color=[MUTED, ACCENT_SOFT, ACCENT][k])
        ax.text(v + 0.0004, y, f"{v:.4f}", va="center", fontsize=8, color=INK if k else INK2)
    ax.set_yticks(list(ys), [r[0] for r in R])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.045)
    ax.set_xlabel("MAP@12, mean of three test weeks")
    ax.spines["left"].set_visible(False)
    xgrid(ax)
    save(fig, "ladder")


# ---------------------------------------------------------------- gain from each kept step
def bridge():
    S = [("First system", 0.036045), ("More sources", 0.036402), ("Item embeddings", 0.036875),
         ("Behaviour features", 0.037362), ("Sequence model", 0.038149), ("Two seeds, weighted weeks", 0.038553),
         ("A year of sequences", 0.038705), ("Week-ahead training", 0.039400), ("More week-ahead training", 0.039851),
         ("No popularity correction", 0.040097), ("Pool, weights, four seeds", 0.040847)]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1))
    n = len(S)
    for i, (lab, v) in enumerate(S):
        y = n - 1 - i
        if i == 0:
            ax.plot(v, y, "o", color=MUTED, ms=6)
            ax.text(v + 0.00008, y, f"{v:.5f}", va="center", fontsize=7.6, color=INK2)
            continue
        prev = S[i - 1][1]
        ax.barh(y, v - prev, left=prev, height=0.62, color=ACCENT)
        ax.plot([prev, prev], [y + 1, y], color=INK2, lw=0.5, ls=(0, (2, 2)))
        last = i == n - 1
        ax.text(v + 0.00008, y, f"+{v - prev:.5f}" + (f"   = {v:.5f}" if last else ""), va="center",
                fontsize=7.6, color=INK if last else INK2, weight="bold" if last else "normal")
    ax.set_yticks(range(n), [s[0] for s in S][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.0358, 0.0418)
    ax.set_xticks([0.036, 0.037, 0.038, 0.039, 0.040, 0.041])
    ax.set_xlabel("MAP@12, mean of three test weeks")
    xgrid(ax)
    save(fig, "bridge")


# ---------------------------------------------------------------- Kaggle leaderboard
def leaderboard():
    with open(ROOT / "autoresearch/villoid_case/kaggle/hm_final_leaderboard.csv") as f:
        scores = sorted((float(r["score"]) for r in csv.DictReader(f)), reverse=True)
    ours = 0.03536
    rank = 1 + sum(s > ours for s in scores)
    n = len(scores)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.42})
    a1.plot(range(1, n + 1), scores, color=MUTED, lw=1.4)
    a1.set_xscale("log")
    a1.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    a1.minorticks_off()
    a1.plot(rank, ours, "o", color=ACCENT, ms=5.5, mec="white", mew=0.8, zorder=4)
    a1.annotate(f"This system: {ours:.5f}\nwould rank {rank} of {n:,}", (rank, ours), xytext=(14, 0.0366),
                fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkB=4))
    med = scores[n // 2]
    a1.axhline(med, color=INK2, lw=0.6, ls=(0, (3, 3)))
    a1.text(1.15, med + 0.0004, f"Median team {med:.4f}", fontsize=7.2, color=INK2)
    a1.set_xlabel("Leaderboard rank (log scale)")
    a1.set_ylabel("Private MAP@12")
    a1.set_ylim(0, 0.042)
    a1.set_yticks([0, 0.01, 0.02, 0.03, 0.04])
    a1.set_title(f"All {n:,} teams", loc="left", color=INK, pad=6)
    ygrid(a1)

    top = [(f"{i + 1}{'st' if i == 0 else 'nd' if i == 1 else 'rd' if i == 2 else 'th'}", s) for i, s in enumerate(scores[:10])]
    rows = top[:rank - 1] + [("This system", ours)] + top[rank - 1:]
    ys = range(len(rows))[::-1]
    for y, (lab, v) in zip(ys, rows):
        mine = lab == "This system"
        a2.barh(y, v, height=0.66, color=ACCENT if mine else MUTED)
        a2.text(v + 0.0001, y, f"{v:.5f}", va="center", fontsize=7, color=INK if mine else INK2)
    a2.set_yticks(list(ys), [r[0] for r in rows], fontsize=7.5)
    a2.tick_params(axis="y", length=0)
    a2.set_xlim(0.033, 0.0392)
    a2.set_xticks([0.033, 0.035, 0.037, 0.039])
    a2.spines["left"].set_visible(False)
    a2.set_xlabel("Private MAP@12")
    a2.set_title("The top ten", loc="left", color=INK, pad=6)
    xgrid(a2)
    save(fig, "leaderboard")
    return rank, n, med


# ---------------------------------------------------------------- score by customer recency
def recency():
    L = ["≤ 7 days", "8–14", "15–28", "29–56", "57–112", "113–365", "Over a year,\nor new"]
    V = [0.0812, 0.0326, 0.0244, 0.0189, 0.0197, 0.0183, 0.0075]
    S = [46.8, 11.2, 13.0, 11.5, 8.4, 6.9, 2.3]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    for i, v in enumerate(V):
        ax.bar(i, v, width=0.62, color=ACCENT if i == 0 else MUTED)
        ax.text(i, v + 0.0015, f"{v:.4f}\n{S[i]}% of score", ha="center", va="bottom", fontsize=7.2,
                color=INK if i == 0 else INK2, linespacing=1.25)
    ax.set_xticks(range(len(L)), L)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_ylim(0, 0.1)
    ax.set_ylabel("MAP@12")
    ax.set_xlabel("Days since the customer's last purchase")
    ygrid(ax)
    save(fig, "recency")


# ---------------------------------------------------------------- where the ranker puts found items
def rank_cdf():
    K = [12, 24, 50, 100, 150]
    V = [29.6, 42.5, 60.8, 80.9, 90.9]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.2))
    ax.axvspan(0, 12, color="#EEF3FB", zorder=0)
    ax.text(6, 97, "Top\n12", ha="center", va="top", fontsize=7.2, color=ACCENT)
    ax.plot([0] + K, [0] + V, color=ACCENT, lw=1.6, zorder=3)
    for k, v in zip(K, V):
        ax.plot(k, v, "o", color=ACCENT, ms=5 if k == 12 else 4, mec="white", mew=0.7, zorder=4)
        ax.text(k + 2.5, v - 6.5, f"{v:.0f}%", fontsize=7.6, color=INK if k == 12 else INK2)
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 12, 24, 50, 100, 150])
    ax.set_xlabel("Rank given by the ranker")
    ax.set_ylabel("Found items ranked\nat or above (%)")
    ygrid(ax)
    save(fig, "rank_cdf")


# ---------------------------------------------------------------- oracle probes: what information is missing
def ceiling():
    """Loop R's oracle probes on the week of 19 August 2020 (r_probe_0819.txt on branch claude/overnight-r-ranker-acfdf8:
    the production ranker retrained with one extra column of future information, half of the buyers, one bag) and the
    perfect ranking of the same candidates (ceiling_inputs_0819.txt, all buyers)."""
    R = [
        ("The system, nothing extra", 0.0347, 0),
        ("+ the customer's basket size that week", 0.0357, 1),
        ("+ each product's sales that week", 0.0391, 1),
        ("+ each product's sales growth that week", 0.0403, 1),
        ("+ the colours the customer buys", 0.0850, 2),
        ("+ the product types the customer buys", 0.0912, 2),
        ("+ the departments the customer buys from", 0.1055, 2),
        ("+ the type and colour combinations", 0.1574, 2),
        ("Every bought candidate ranked first", 0.2236, 3),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
    ys = range(len(R))[::-1]
    for y, (lab, v, k) in zip(ys, R):
        ax.barh(y, v, height=0.62, color=[INK2, MUTED, ACCENT, ACCENT_SOFT][k])
        ax.text(v + 0.002, y, f"{v:.3f}", va="center", fontsize=8, color=INK if k in (0, 2) else INK2)
    ax.set_yticks(list(ys), [r[0] for r in R])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.25)
    ax.set_xlabel("MAP@12, week of 19 August 2020")
    ax.spines["left"].set_visible(False)
    xgrid(ax)
    save(fig, "ceiling")


if __name__ == "__main__":
    ceiling()
    progress()
    ladder()
    bridge()
    print("leaderboard rank, teams, median:", leaderboard())
    recency()
    rank_cdf()
    print("wrote", sorted(p.name for p in OUT.iterdir()))


# ---------------------------------------------------------------- appendix table of kept steps
KEPT = {
    "9be933b": ("--", "First two-stage system (end of the first harness)"),
    "0479564": ("B1", "Time-decayed co-purchase similarity; trending products"),
    "10b7e6f": ("B2", "SVD item embeddings as a source and a feature"),
    "284b3d0": ("B3", "Online share of customer and product"),
    "0609deb": ("B3", "Discount against the 8-week price"),
    "2961cd5": ("B3", "The customer's habit of repeat purchases"),
    "be7ca20": ("B6", "Sequence model (SASRec) as a source and a feature"),
    "94377d2": ("B6", "40 sequence-model candidates, 40 popular"),
    "091fc36": ("B6", "Sequence model with 96 dimensions, 3 epochs"),
    "ee84afa": ("B9", "Relative sequence score; cached snapshots (tie, faster)"),
    "90d5133": ("B10", "Two sequence-model seeds"),
    "1b55b43": ("B10", "Label weeks weighted 0.75 per week back"),
    "5053deb": ("B13", "Sequence pretraining on a year instead of six months"),
    "8874889": ("B14", "Week-ahead fine-tune"),
    "c2a0076": ("B15", "Two week-ahead epochs"),
    "1cd3ff9": ("B15", "Week-ahead pretraining over 16 weeks"),
    "1d28551": ("B17", "Week-ahead loss without the log-$Q$ correction"),
    "ca12133": ("B17", "Sequence-model pool of 8,000 products"),
    "1fe1e41": ("B21", "Week-ahead pairs weighted so each customer counts once"),
    "dcdc409": ("B21", "Three sequence-model seeds"),
    "ae3c424": ("B22", "Training frames reused across test weeks (tie, faster)"),
    "98194a1": ("B23", "Four sequence-model seeds (submitted to Kaggle)"),
    "0d2eb85": ("B24", "Two rankers on different negative samples (not confirmed)"),
}


def kept_table():
    import re
    lines = []
    for r in read_log(HM / "results_v2.tsv", full_only=True):
        if r["status"] != "keep":
            continue
        bet, text = KEPT[r["commit"]]
        weeks = re.search(r"weeks ([0-9.]+) ([0-9.]+) ([0-9.]+)", r["description"]).groups()
        lines.append(f"    {bet} & {text} & " + " & ".join(weeks) + f" & {float(r['map12']):.6f} \\\\")
    assert len(lines) == len(KEPT), (len(lines), len(KEPT))
    head = ("% Generated by make_figures.py from autoresearch/hm/results_v2.tsv. Do not edit by hand.\n"
            "\\begin{tabularx}{\\linewidth}{@{}lLrrrr@{}}\n  \\toprule\n"
            "  Bet & Change & 2 Sep & 9 Sep & 16 Sep & Mean \\\\\n  \\midrule\n")
    tail = "  \\bottomrule\n\\end{tabularx}\n"
    (OUT.parent / "kept_table.tex").write_text(head + "\n".join(lines) + "\n" + tail)


kept_table()
