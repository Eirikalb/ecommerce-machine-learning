"""C116: what to put in the second-purchase email (Villoid replica, five samples).

Who: new customers (first purchase on day f >= 2018-12-20) still waiting at day 14 who buy again in days 15-70 (the
C114 nudge window). The email goes out on T = f + 14; everything it shows is computed from data before the start of
T's week (the replica's own sales; CLIP image embeddings are article data). Target: the second basket (all articles
bought on the second purchase day); also hit rate (>= 1 of the 12 bought).
Candidates (12 articles each; the catalogue = articles the replica sold in the 91 days before; popularity = units in
the 28 days before):
  global best sellers          the 12 best sellers
  own first-order articles     the articles of the first basket again
  style variants and colours   other articles of the first basket's products (same style, other colour or print)
  CLIP-similar                 catalogue articles closest to the first basket's mean image, other products only
  bought together              products most often in the same basket as the first basket's products (365 days
                               before), each product's best-selling article
  department best sellers      best sellers in the first basket's departments, slots by share
  new arrivals                 articles first sold in the 28 days before, in the first basket's departments
  blend                        4 style variants + 4 bought together + 4 CLIP-similar
  own + variants + department  4 first-order articles + 4 style variants + 4 department best sellers (C62's mix 2)
Gaps are filled with the department best sellers, then the global ones. Score: MAP@12 (H&M definition) and hit rate.

usage: secondbasket.py run [--data villoid | villoid_s1 ..]
       secondbasket.py report
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
from winback import apk, fill, K  # noqa: E402

BURN = cp.day("2018-12-20")
DAY, WIN = 14, 56
DIR = os.path.join(HERE, ".cache", "secondbasket")
RANKERS = ["global best sellers", "own first-order articles", "style variants and colours", "CLIP-similar",
           "bought together", "department best sellers", "new arrivals", "blend", "own + variants + department"]
DESC = ["same article as the first basket", "same style, another colour", "first basket's departments",
        "first basket's product types", "bought-together partner of a first-basket product",
        "new arrival (first sold in the 28 days before the email)", "in the catalogue at the email (sold in 91 days)",
        "a top-1% best seller of the 28 days before"]


def setup(data):
    if data != "hm":
        s = data[len("villoid"):]
        cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{s}")
        cp.CACHE = os.path.join(HERE, ".cache", f"villoid{s}")


def run(data):
    setup(data)
    t0 = time.time()
    tx = cp._load("full")
    last = int(tx.day.max())
    art = cp._articles().sort_values("article_id")
    aid = art.article_id.values.astype(np.int64)
    na = len(aid)
    dept = art.department_no.astype("category").cat.codes.values.astype(np.int64)
    ptype = art.product_type_no.astype("category").cat.codes.values.astype(np.int64)
    prod = art.product_code.astype("category").cat.codes.values.astype(np.int64)
    ai = np.searchsorted(aid, tx.art).astype(np.int64)
    day = tx.day.astype(np.int64)
    cid = tx.cid.astype(np.int64)
    first_sale = np.full(na, 1 << 20, np.int64)
    np.minimum.at(first_sale, ai, day)
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.expanduser("~/.cache/hm/clip_vitb32.parquet"))
    E = np.zeros((na, 512), np.float32)
    ci = np.searchsorted(aid, t.column("article_id").to_numpy().astype(np.int64))
    for j in range(512):
        E[ci, j] = t.column(f"e{j}").to_numpy()
    has_img = np.zeros(na, bool)
    has_img[ci] = True
    del t
    # baskets: (cid, day)
    key = cid * 2048 + day
    o = np.argsort(key, kind="stable")
    ks, ao = key[o], ai[o]
    st = np.concatenate([[0], np.flatnonzero(np.diff(ks)) + 1])
    ek = ks[st]
    ec, ed = ek // 2048, ek % 2048
    first = np.searchsorted(ek, ec * 2048, side="left") == np.arange(len(ek))
    i0 = np.flatnonzero(first)
    nx = np.minimum(i0 + 1, len(ek) - 1)
    same = (i0 + 1 < len(ek)) & (ec[nx] == ec[i0])
    f, s2 = ed[i0], np.where(same, ed[nx], 1 << 20)
    sel = (f >= BURN) & (s2 > f + DAY) & (s2 <= f + DAY + WIN) & (f + DAY + WIN <= last)
    cust_first, cust_second = i0[sel], nx[sel]
    T = f[sel] + DAY
    W0 = int(T.min())
    blk = (T - W0) // 7
    bend = np.append(st, len(ks))

    def items(ev):
        return ao[bend[ev]:bend[ev + 1]]

    ev_day_of_row = np.repeat(ed, np.diff(bend))
    agg = {r: {"map": [], "hit": []} for r in RANKERS}
    desc = {d: [] for d in DESC}
    for b in np.unique(blk):
        B = W0 + 7 * int(b)
        m = np.flatnonzero(blk == b)
        r28 = (day >= B - 28) & (day < B)
        u28 = np.bincount(ai[r28], minlength=na).astype(np.float64)
        u91 = np.bincount(ai[(day >= B - 91) & (day < B)], minlength=na).astype(np.float64)
        pop = u28 + 1e-3 * u91
        cat = np.flatnonzero(u91 > 0)
        glob = list(cat[np.argsort(-pop[cat], kind="mergesort")[:K]])
        best1 = u28 >= np.quantile(u28[u28 > 0], 0.99) if (u28 > 0).any() else np.zeros(na, bool)
        cat_by = {}
        for k_, a_ in zip(dept[cat], cat):
            cat_by.setdefault(int(k_), []).append(int(a_))
        dept_top = {k_: sorted(v, key=lambda q: -pop[q])[:40] for k_, v in cat_by.items()}
        prod_arts = {}
        for a_ in cat:
            prod_arts.setdefault(int(prod[a_]), []).append(int(a_))
        prod_best = {p_: max(v, key=lambda q: pop[q]) for p_, v in prod_arts.items()}
        newc = cat[(first_sale[cat] >= B - 28) & (first_sale[cat] < B)]
        new_by = {}
        for a_ in newc[np.argsort(-pop[newc], kind="mergesort")]:
            new_by.setdefault(int(dept[a_]), []).append(int(a_))
        # bought together: product pairs in baskets of the 365 days before B
        rows = (ev_day_of_row >= B - 365) & (ev_day_of_row < B)
        bid = np.repeat(np.arange(len(st)), np.diff(bend))[rows]
        bp = pd.DataFrame({"b": bid, "p": prod[ao[rows]]}).drop_duplicates()
        pr = bp.merge(bp, on="b")
        pr = pr[pr.p_x != pr.p_y].groupby(["p_x", "p_y"]).size().rename("n").reset_index()
        pr = pr.sort_values(["p_x", "n"], ascending=[True, False])
        partners = {int(k_): v.p_y.values[:20] for k_, v in pr.groupby("p_x")}
        ci_img = cat[has_img[cat]]
        Ec = E[ci_img]
        for i in m:
            fb = items(cust_first[i])
            sb = set(items(cust_second[i]).tolist())
            fb_prod = list(dict.fromkeys(prod[fb].tolist()))
            depts = np.bincount(dept[fb])
            dorder = np.argsort(-depts)
            dorder = dorder[depts[dorder] > 0][:4]
            share = depts[dorder] / depts[dorder].sum()
            dl = []
            for kk, sl in zip(dorder, np.maximum(np.round(share * K).astype(int), 1)):
                dl += dept_top.get(int(kk), [])[:sl]
            dbest = fill(dl, glob)
            L = {"global best sellers": glob, "department best sellers": dbest,
                 "own first-order articles": fill(list(dict.fromkeys(fb.tolist())), dbest)}
            fbs = set(fb.tolist())
            var = []
            for p_ in fb_prod:
                var += [a_ for a_ in sorted(prod_arts.get(p_, []), key=lambda q: -pop[q]) if a_ not in fbs][:3]
            L["style variants and colours"] = fill(var, dbest)
            part = []
            for rk in range(20):
                for p_ in fb_prod:
                    pp = partners.get(p_, [])
                    if rk < len(pp) and int(pp[rk]) in prod_best and int(pp[rk]) not in fb_prod:
                        part.append(prod_best[int(pp[rk])])
            L["bought together"] = fill(part, dbest)
            img = fb[has_img[fb]]
            clip = []
            if len(img) and len(ci_img):
                q = E[img].mean(0)
                q /= max(np.linalg.norm(q), 1e-6)
                sim = Ec @ q
                for j in np.argsort(-sim):
                    a_ = int(ci_img[j])
                    if prod[a_] not in fb_prod:
                        clip.append(a_)
                    if len(clip) >= K:
                        break
            L["CLIP-similar"] = fill(clip, dbest)
            nl = []
            for kk in dorder:
                nl += new_by.get(int(kk), [])[:4]
            L["new arrivals"] = fill(nl, dbest)
            L["blend"] = fill(var[:4] + part[:4] + clip[:4], dbest)
            L["own + variants + department"] = fill(list(dict.fromkeys(fb.tolist()))[:4] + var[:4] + dbest[:4], dbest)
            for r in RANKERS:
                agg[r]["map"].append(apk(sb, L[r]))
                agg[r]["hit"].append(len(sb & set(L[r])) > 0)
            sbl = list(sb)
            pset = set()
            for p_ in fb_prod:
                pset |= set(int(q) for q in partners.get(p_, []))
            desc[DESC[0]].append(np.mean([a_ in fbs for a_ in sbl]))
            desc[DESC[1]].append(np.mean([(prod[a_] in fb_prod) and (a_ not in fbs) for a_ in sbl]))
            desc[DESC[2]].append(np.mean([depts[dept[a_]] > 0 if dept[a_] < len(depts) else False for a_ in sbl]))
            fpt = set(ptype[fb].tolist())
            desc[DESC[3]].append(np.mean([ptype[a_] in fpt for a_ in sbl]))
            desc[DESC[4]].append(np.mean([prod[a_] in pset for a_ in sbl]))
            desc[DESC[5]].append(np.mean([(first_sale[a_] >= B - 28) & (first_sale[a_] < B) for a_ in sbl]))
            desc[DESC[6]].append(np.mean([u91[a_] > 0 for a_ in sbl]))
            desc[DESC[7]].append(np.mean([best1[a_] for a_ in sbl]))
    res = {"data": data, "customers": int(len(T)), "weeks": int(len(np.unique(blk))),
           "rankers": {r: {"map12": float(np.mean(v["map"])), "hit": float(np.mean(v["hit"]))} for r, v in agg.items()},
           "describe": {d: float(np.mean(v)) for d, v in desc.items()}}
    os.makedirs(DIR, exist_ok=True)
    json.dump(res, open(os.path.join(DIR, f"{data}.json"), "w"), indent=1)
    for r in RANKERS:
        print(f"{data} {r:<28} MAP@12 {res['rankers'][r]['map12']:.4f}  hit {res['rankers'][r]['hit']:.3f}")
    print(f"{data}: {res['customers']:,} customers, {time.time() - t0:.0f}s")


def report(out_md=os.path.join(HERE, "analysis_secondbasket.md")):
    R = [json.load(open(os.path.join(DIR, f"{d}.json"))) for d in
         ("villoid", "villoid_s1", "villoid_s2", "villoid_s3", "villoid_s4") if os.path.exists(os.path.join(DIR, f"{d}.json"))]
    out = []
    say = out.append
    n = sum(r["customers"] for r in R)
    say("# C116: what to put in the second-purchase email (Villoid replica)")
    say("")
    say(f"New customers still waiting at day 14 who buy again in days 15-70 (the C114 nudge window): {n:,} customers "
        f"over {len(R)} replica samples ({n / len(R):,.0f} per sample, first purchases Dec 2018 - Jul 2020). The email "
        "is built on day 14 from the replica's own sales before that week. Target: the second basket. Means over the "
        "samples, min - max in brackets.")
    say("")
    say("## What the second basket holds (share of its items)")
    say("")
    say("| | share |")
    say("|---|---|")
    for d in DESC:
        v = [r["describe"][d] for r in R]
        say(f"| {d} | {np.mean(v):.1%} ({min(v):.1%} - {max(v):.1%}) |")
    say("")
    say("## Which 12 articles to show")
    say("")
    say("| candidates | MAP@12, second basket | at least one hit |")
    say("|---|---|---|")
    rows = sorted(RANKERS, key=lambda r: -np.mean([x["rankers"][r]["map12"] for x in R]))
    summ = {}
    for r in rows:
        mp = [x["rankers"][r]["map12"] for x in R]
        ht = [x["rankers"][r]["hit"] for x in R]
        say(f"| {r} | {np.mean(mp):.4f} ({min(mp):.4f} - {max(mp):.4f}) | {np.mean(ht):.1%} ({min(ht):.1%} - "
            f"{max(ht):.1%}) |")
        summ[r] = {"map12": float(np.mean(mp)), "map12_min": float(min(mp)), "map12_max": float(max(mp)),
                   "hit": float(np.mean(ht))}
    say("")
    best, own = summ["own + variants + department"], summ["own first-order articles"]
    say(f"- **Show the first order again, then its other colours, then the department's best sellers.** That mix "
        f"(4 + 4 + 4) gives MAP@12 {best['map12']:.4f} and a hit for {best['hit']:.1%} of the returners, against "
        f"{summ['global best sellers']['map12']:.4f} / {summ['global best sellers']['hit']:.1%} for the global best "
        f"sellers and {summ['new arrivals']['map12']:.4f} / {summ['new arrivals']['hit']:.1%} for new arrivals. "
        f"The first order alone gets most of it ({own['map12']:.4f}): a second basket often repeats an article, "
        "possibly a size exchange, which purchase data cannot tell apart from a re-buy.")
    say("- **Similarity does not travel at this size.** Bought-together partners and CLIP-similar items score below "
        "the global best sellers: one replica year has too few baskets for stable partners, and looks alone pick "
        "articles nobody in a 22k-customer base bought. The win-back case found the same order (C62).")
    say("- **A third of the second basket cannot be shown on day 14:** "
        f"{1 - np.mean([r['describe'][DESC[6]] for r in R]):.0%} of its items had not sold on the replica in the 91 "
        "days before (launched later, or not sold recently at this size). A second email a few weeks on, with the "
        "new arrivals, is the way to reach the later launches.")
    say("")
    P = {d: json.load(open(os.path.join(DIR, f"{d}.json"))) for d in ("villoid_premium", "villoid_premium2")
         if os.path.exists(os.path.join(DIR, f"{d}.json"))}
    if len(P) == 2:
        say("## C120: with a premium-shaped base (C113)")
        say("")
        say(f"The same test on the premium replicas (basket ×1.5 / ×2, repeat gap ×1.6 / ×2.5): "
            f"{P['villoid_premium']['customers']:,} and {P['villoid_premium2']['customers']:,} new customers buy again "
            "in days 15-70 (fewer return within the window when gaps are longer).")
        say("")
        say("| candidates | replica (five samples): MAP@12 / hit | premium | strong premium |")
        say("|---|---|---|---|")
        for r in rows:
            cells = [f"{summ[r]['map12']:.4f} / {summ[r]['hit']:.1%}"]
            for d in ("villoid_premium", "villoid_premium2"):
                q = P[d]["rankers"][r]
                cells.append(f"{q['map12']:.4f} / {q['hit']:.1%}")
            say(f"| {r} | " + " | ".join(cells) + " |")
        say("")
        say("- **The same content wins.** First order + other colours + department best sellers stays on top "
            f"({P['villoid_premium']['rankers']['own + variants + department']['map12']:.4f} and "
            f"{P['villoid_premium2']['rankers']['own + variants + department']['map12']:.4f}), and the ranking of the "
            "others hardly moves. The hit rate holds at about 11% (bigger first baskets give more articles to show), "
            "while MAP falls a little as the second basket spreads over more articles. Image similarity and "
            "bought-together stay at the bottom.")
        say("")
        summ_p = {d: P[d]["rankers"] for d in P}
    else:
        summ_p = {}
    say("")
    open(out_md, "w").write("\n".join(out) + "\n")
    json.dump({"customers": n, "rankers": summ, "premium": summ_p,
               "describe": {d: float(np.mean([r["describe"][d] for r in R])) for d in DESC}},
              open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["run", "report"])
    a.add_argument("--data", default="villoid")
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "run":
        run(x.data)
    else:
        report()


if __name__ == "__main__":
    main()
