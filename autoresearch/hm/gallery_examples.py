"""A local gallery of example customers for the week of 19 August 2020 (an analysis week, not a val or check week).

For each kind of shopper it shows what they bought before, what they bought in the week (and what happened to each
purchase in the system), and the system's 12, with product photos and the source that proposed each product.

The page shows individual (anonymised) customers and H&M's product photos, which may not be republished, so it is
written to autoresearch/hm/local/, which git ignores. Do not publish or commit it.
Usage: .venv/bin/python -I autoresearch/hm/gallery_examples.py [examples per kind=2]
"""
import base64
import html
import io
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

D = os.path.expanduser("~/.cache/hm")
C = os.path.join(D, "ceiling")
W = pd.Timestamp("2020-08-19")
K = 12
N_RANDOM = int(sys.argv[1]) if len(sys.argv) > 1 else 2
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local", "gallery_0819.html")
rng = np.random.default_rng(11)
SOURCE_LABEL = {"rep_rank": "bought before", "pair_n": "bought together", "pop_rank": "best seller",
                "pop_age_rank": "age-band best seller", "pc_n": "other colour of a style", "trend_rank": "trending",
                "pt_rank": "popular in their types", "emb_rank": "item embedding", "seq_rank": "sequence model",
                "clip_rank": "photo similarity"}

art = pd.read_parquet(os.path.join(D, "articles.parquet")).set_index("article_id")
cands = pd.read_parquet(os.path.join(C, "cands_0819.parquet"))
cands["rank"] = cands.groupby("cid")["score"].rank(ascending=False, method="first").astype(int)
ncand = cands.groupby("cid").size()
truth = pd.read_parquet(os.path.join(C, "truth_0819.parquet"))
preds = pd.read_parquet(os.path.join(C, "preds_0819.parquet")).sort_values(["cid", "pos"])
cus = pd.read_parquet(os.path.join(D, "customers.parquet"), columns=["cid", "age"]).set_index("cid")["age"]
tx = pd.read_parquet(os.path.join(D, "transactions.parquet"),
                     columns=["t_dat", "cid", "article_id", "sales_channel_id"], filters=[("t_dat", "<", W)])
first_sold = tx.groupby("article_id")["t_dat"].min()
buyers = np.sort(truth["cid"].unique())
hb = tx[tx["cid"].isin(buyers)]
del tx
last = hb.groupby("cid")["t_dat"].max()
n_all = hb.groupby("cid").size()
n365 = hb[hb["t_dat"] >= W - pd.Timedelta(days=365)].groupby("cid").size()
types_before = hb.assign(pt=art.loc[hb["article_id"], "product_type_name"].to_numpy())[["cid", "pt"]].drop_duplicates()

# ---------------------------------------------------------------- kinds of shopper
days = (W - last.reindex(buyers)).dt.days.to_numpy()
y365 = n365.reindex(buyers).fillna(0).to_numpy()
kind = np.select([np.isnan(days), days <= 7, days > 365, y365 <= 5],
                 ["new", "weekly", "lapsed", "occasional"], "regular")
KINDS = [("weekly", "Weekly shoppers", "bought something in the 7 days before the week"),
         ("regular", "Regulars", "6 or more purchases in the year before, the last 8 to 365 days ago"),
         ("occasional", "Occasional shoppers", "1 to 5 purchases in the year before, the last over 7 days ago"),
         ("lapsed", "Lapsed customers", "nothing bought in the year before, but older purchases"),
         ("new", "New customers", "no purchase before the week")]
kind_of = pd.Series(kind, index=buyers)

# per-customer outcome
t = truth[["cid", "article_id"]].merge(cands[["cid", "article_id", "rank"]], on=["cid", "article_id"], how="left")
p = preds.merge(truth[["cid", "article_id"]].assign(hit=1), on=["cid", "article_id"], how="left").fillna({"hit": 0})
p["cum"] = p.groupby("cid")["hit"].cumsum()
p["prec"] = np.where(p["hit"] > 0, p["cum"] / (p["pos"] + 1), 0)
m = truth.groupby("cid").size()
ap = (p.groupby("cid")["prec"].sum().reindex(buyers).fillna(0) / np.minimum(m.reindex(buyers), K)).rename("ap")
hits = p.groupby("cid")["hit"].sum().reindex(buyers).fillna(0)
t["pt"] = art.loc[t["article_id"], "product_type_name"].to_numpy()
p12 = preds.assign(pt=art.loc[preds["article_id"], "product_type_name"].to_numpy())[["cid", "pt"]].drop_duplicates()
t = t.merge(p12.assign(type_in_12=True), on=["cid", "pt"], how="left").fillna({"type_in_12": False})
t["kind"] = kind_of.reindex(t["cid"]).to_numpy()

# ---------------------------------------------------------------- photos
_thumbs = {}


def thumb(a):
    if a not in _thumbs:
        s = f"{a:010d}"
        path = os.path.join(D, "images", s[:3], s + ".jpg")
        uri = None
        if os.path.exists(path):
            im = Image.open(path).convert("RGB")
            im.thumbnail((200, 150))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=72)
            uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        _thumbs[a] = uri
    return _thumbs[a]


def tile(a, note="", cls="", sub=""):
    r = art.loc[a]
    u = thumb(a)
    img = (f'<img src="{u}" alt="{html.escape(r["prod_name"])}">' if u
           else f'<div class="noimg">{html.escape(r["product_type_name"])}</div>')
    return (f'<figure class="tile {cls}">{img}<figcaption><b>{html.escape(r["prod_name"][:26])}</b>'
            f'<span>{html.escape(r["product_type_name"])} · {html.escape(r["colour_group_name"])}</span>'
            + (f'<span class="note">{note}</span>' if note else "") + (f'<span class="sub">{sub}</span>' if sub else "")
            + "</figcaption></figure>")


# ---------------------------------------------------------------- one customer
def customer_card(c, k_label, picked):
    h = hb[hb["cid"] == c].sort_values("t_dat", ascending=False)
    age = cus.get(c, np.nan)
    age_s = f"{int(age // 5 * 5)}–{int(age // 5 * 5 + 4)}" if not np.isnan(age) else "unknown"
    out = [f'<section class="card"><header><h3>{k_label}, age {age_s}</h3>']
    if len(h):
        online = (h["sales_channel_id"] == 2).mean()
        pts = art.loc[h["article_id"], "product_type_name"].value_counts().head(4)
        cols = art.loc[h["article_id"], "colour_group_name"].value_counts().head(3)
        dl = (W - h["t_dat"].iloc[0]).days
        out.append(f'<p>{len(h)} purchase{"s" if len(h) != 1 else ""} in all, {int(n365.get(c, 0))} in the year before '
                   f'the week; the last {dl} day{"s" if dl != 1 else ""} before the week; {online:.0%} online.<br>Most bought types: '
                   + ", ".join(f"{html.escape(k)} {v}" for k, v in pts.items()) + ". Colours: "
                   + ", ".join(f"{html.escape(k)} {v}" for k, v in cols.items()) + ".</p>")
    else:
        out.append("<p>No purchase before the week.</p>")
    if picked:
        out.append('<p class="picked">Picked from the customers whose 12 contained at least one purchase.</p>')
    out.append("</header>")

    if len(h):
        hh = h.groupby("article_id", sort=False).agg(d=("t_dat", "first"), n=("t_dat", "size")).reset_index().head(14)
        out.append('<h4>Bought before, most recent first</h4><div class="row">')
        for _, r in hh.iterrows():
            dd = (W - r["d"]).days
            out.append(tile(r["article_id"], f'{dd} day{"s" if dd != 1 else ""} before' + (f' · ×{r["n"]}' if r["n"] > 1 else "")))
        out.append("</div>")

    out.append('<h4>Bought in the week, and what the system did with it</h4><div class="row">')
    tc = t[t["cid"] == c]
    tb = set(types_before.loc[types_before["cid"] == c, "pt"])
    for _, r in tc.iterrows():
        a = r["article_id"]
        if not np.isnan(r["rank"]) and r["rank"] <= K:
            note, cls = f'in the 12, at {int(r["rank"])}', "hit"
        elif not np.isnan(r["rank"]):
            note, cls = f'candidate, ranked {int(r["rank"])} of {ncand[c]}', "found"
        elif a not in first_sold.index:
            note, cls = "first sold this week: could not be found", "miss"
        else:
            note, cls = "not among the candidates", "miss"
        sub = ("type was in the 12" if r["type_in_12"] else "type not in the 12") + " · " + \
              ("a type they bought before" if r["pt"] in tb else "a type new to them")
        out.append(tile(a, note, cls, sub))
    out.append("</div>")

    out.append('<h4>The system\'s 12</h4><div class="row">')
    own = set(tc["article_id"])
    cc = cands[cands["cid"] == c].set_index("article_id")
    for _, r in preds[preds["cid"] == c].iterrows():
        a = r["article_id"]
        srcs = [SOURCE_LABEL[s] for s in SOURCE_LABEL if s in cc.columns and a in cc.index and not pd.isna(cc.at[a, s])]
        out.append(tile(a, f'{int(r["pos"]) + 1}' + (" · bought" if a in own else ""), "hit" if a in own else "",
                        ", ".join(srcs[:3])))
    out.append("</div></section>")
    return "\n".join(out)


# ---------------------------------------------------------------- page
CSS = """
:root{--bg:#fff;--fg:#1d1d1f;--mut:#6e6e73;--card:#f5f5f7;--line:#d2d2d7;--hit:#1f8a4c;--found:#b26a00;--miss:#8e8e93}
@media (prefers-color-scheme:dark){:root{--bg:#161617;--fg:#f5f5f7;--mut:#a1a1a6;--card:#232325;--line:#3a3a3c;
--hit:#3ccf7a;--found:#f0a030;--miss:#8e8e93}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:26px;margin:0 0 8px}h2{font-size:21px;margin:40px 0 4px}h3{font-size:17px;margin:0}
h4{font-size:13px;font-weight:600;color:var(--mut);margin:18px 0 8px;text-transform:none}
p{margin:6px 0;max-width:820px}.lede{color:var(--mut)}
table{border-collapse:collapse;margin:16px 0;font-variant-numeric:tabular-nums}
td,th{padding:6px 12px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
th{font-weight:600;font-size:13px;color:var(--mut)}
.card{background:var(--card);border-radius:14px;padding:18px 20px;margin:16px 0}
.card header p{color:var(--mut);font-size:14px}.picked{font-style:italic}
.row{display:flex;flex-wrap:wrap;gap:10px}
.tile{margin:0;width:112px;font-size:11.5px;line-height:1.3}
.tile img,.tile .noimg{width:112px;height:150px;object-fit:contain;background:#fff;border-radius:8px;
border:2px solid transparent;box-sizing:border-box}
.tile .noimg{display:flex;align-items:center;justify-content:center;text-align:center;color:#6e6e73;padding:6px}
.tile figcaption{display:flex;flex-direction:column;margin-top:4px}.tile figcaption span{color:var(--mut)}
.tile .note{font-weight:600;color:var(--fg)}.tile .sub{font-size:10.5px}
.tile.hit img,.tile.hit .noimg{border-color:var(--hit)}.tile.hit .note{color:var(--hit)}
.tile.found img,.tile.found .noimg{border-color:var(--found)}.tile.found .note{color:var(--found)}
.tile.miss .note{color:var(--miss)}
.legend span{display:inline-block;margin-right:18px}.sw{display:inline-block;width:12px;height:12px;border-radius:3px;
border:2px solid;vertical-align:-2px;margin-right:6px}
"""

hp = p[p["hit"] > 0][["cid", "article_id"]]
lastbuy = hb.groupby(["cid", "article_id"])["t_dat"].max().rename("lb").reset_index()
hp = hp.merge(lastbuy, on=["cid", "article_id"], how="left")
rebuy = hp["lb"].notna().mean()
rebuy14 = ((W - hp["lb"]).dt.days <= 14).mean()
print(f"hits: {len(hp):,}; bought before {rebuy:.3f}; within 14 days {rebuy14:.3f}")
rows = []
for k, name, _ in KINDS:
    b = kind_of.index[kind_of == k]
    tk = t[t["kind"] == k]
    rows.append(f"<tr><td>{name}</td><td>{len(b) / len(buyers):.0%}</td><td>{ap.reindex(b).mean():.3f}</td>"
                f"<td>{(hits.reindex(b) > 0).mean():.0%}</td><td>{tk['rank'].notna().mean():.0%}</td>"
                f"<td>{(tk['rank'] <= K).mean():.1%}</td><td>{tk['type_in_12'].mean():.0%}</td></tr>")

parts = [f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,
initial-scale=1"><title>Example predictions, week of 19 August 2020</title><style>{CSS}</style></head><body><main>
<h1>What the recommender predicts for different kinds of shopper</h1>
<p class="lede">The week of 19 August 2020 in the H&amp;M data, with the system as it stood before the overnight loops
(MAP@12 0.0345 on this week). Each card is one buyer, with no identifiers. It shows their past purchases, what they
bought in the week, and the 12 products the system would have shown them. Two customers of each kind are drawn at
random. A third is drawn from those the system got at least one purchase right for, to show what a hit looks like.
This page is for local viewing only: it shows H&amp;M's product photos and individual purchase histories.</p>
<p class="legend"><span><i class="sw" style="border-color:var(--hit)"></i>in the 12 (a hit)</span>
<span><i class="sw" style="border-color:var(--found)"></i>among the ~230 candidates, ranked below 12</span>
<span><i class="sw" style="border-color:var(--miss)"></i>not among the candidates</span></p>
<p>Of all {len(hp):,} hits this week, {rebuy:.0%} are a product the customer had bought before, and
{rebuy14:.0%} one they bought in the 14 days before the week. Many of these look like a second size or a replacement.</p>
<table><tr><th>Kind of shopper</th><th>Share of buyers</th><th>MAP@12</th><th>Buyers with a hit</th>
<th>Purchases among candidates</th><th>Purchases in the 12</th><th>Purchases whose type was in the 12</th></tr>
{''.join(rows)}</table>"""]

for k, name, desc in KINDS:
    b = kind_of.index[kind_of == k].to_numpy()
    parts.append(f"<h2>{name}</h2><p class='lede'>{desc[0].upper() + desc[1:]}.</p>")
    pick = list(rng.choice(b, size=min(N_RANDOM, len(b)), replace=False))
    for c in pick:
        parts.append(customer_card(c, name[:-1] if name.endswith("s") else name, False))
    hb_ = np.setdiff1d(b[(hits.reindex(b) > 0).to_numpy()], pick)
    if len(hb_):
        parts.append(customer_card(rng.choice(hb_), name[:-1] if name.endswith("s") else name, True))
    print(f"{name}: done", flush=True)

parts.append("</main></body></html>")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    f.write("\n".join(parts))
print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB, {sum(v is not None for v in _thumbs.values())} photos)")
