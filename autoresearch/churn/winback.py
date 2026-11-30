"""C62: what to show a lapsing customer. For the customers on the value-ranked retention list (top 5% of the base by
expected lost value at T, the best model's dumps) who do come back within 56 days, what do they buy, and which
simple ranker predicts it?

Targets: the first return basket (all articles bought on the first purchase day in [T, T + 56)) and, second, all
articles bought in [T, T + 56).
Descriptive: the share of returned items that are an article the customer bought before, in one of their top-2
departments (by items in the 365 days before T), a new arrival (first sold within the 28 days before T, or launched
after T), a best seller (top 1% of articles by units in the 28 days before T).
Rankers (12 articles each, all from data before T):
  global best sellers      the 12 articles with most units in the 7 days before T
  own past articles        the customer's own articles of the last 365 days by count, then recency
  own departments          best sellers of the last 28 days in the customer's departments, slots in proportion to
                           their share of the customer's items
  own product types        the same for product types (finer than departments)
  new arrivals, own taste  articles first sold in the 28 days before T, in the customer's departments, the
                           customer's most bought colours first, then by units
  new arrivals, image      new arrivals ranked by CLIP image similarity to the mean of the customer's past items
  mix                      4 own past articles + 8 own-department best sellers
Gaps are filled with the global best sellers. Score: MAP@12 (H&M definition), hit rate (>= 1 hit).

usage: winback.py [--dates ...] [--out analysis_winback.md]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

OUT = []
K = 12


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def apk(actual, pred, k=K):
    if not actual:
        return 0.0
    hits, s = 0, 0.0
    seen = set()
    for i, p in enumerate(pred[:k]):
        if p in actual and p not in seen:
            hits += 1
            s += hits / (i + 1)
        seen.add(p)
    return s / min(len(actual), k)


def top_by(values, keys, n):
    """For each key value, the indices (into values' domain) sorted by values desc: dict key -> array."""
    o = np.lexsort((-values, keys))
    ks = keys[o]
    starts = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
    ends = np.r_[starts[1:], len(ks)]
    return {int(ks[a]): o[a:min(b, a + n)] for a, b in zip(starts, ends)}


def fill(lst, pad):
    out = list(dict.fromkeys(lst))
    for a in pad:
        if len(out) >= K:
            break
        if a not in out:
            out.append(a)
    return out[:K]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dates", nargs="*", default=cp.TEST_DATES)
    a.add_argument("--out", default="")
    a.add_argument("--max-customers", type=int, default=12_000)
    a.add_argument("--data", default="hm", choices=["hm", "villoid"])
    x = a.parse_args()
    tag = "best"
    if x.data == "villoid":                # the replica and its own model dumps (replica.py run best)
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
        tag = "villoid"
    cp._watchdog(585)
    t0 = time.time()
    tx = cp._load("full")
    art = cp._articles().sort_values("article_id")
    aid = art.article_id.values.astype(np.int64)
    na = len(aid)
    dept = art.department_no.astype("category").cat.codes.values.astype(np.int64)
    ptype = art.product_type_no.astype("category").cat.codes.values.astype(np.int64)
    colour = art.perceived_colour_master_id.astype("category").cat.codes.values.astype(np.int64)
    prod = art.product_code.astype("category").cat.codes.values.astype(np.int64)
    igroup = art.index_group_name.astype("category").cat.codes.values.astype(np.int64)
    first_sale = np.full(na, 1 << 20, np.int64)
    for s in range(0, len(tx), 4_000_000):
        np.minimum.at(first_sale, np.searchsorted(aid, tx.art[s:s + 4_000_000]), tx.day[s:s + 4_000_000].astype(np.int64))
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.expanduser("~/.cache/hm/clip_vitb32.parquet"))
    E = np.zeros((na, 512), np.float32)
    ci = np.searchsorted(aid, t.column("article_id").to_numpy().astype(np.int64))
    for j in range(512):
        E[ci, j] = t.column(f"e{j}").to_numpy()
    has_img = np.zeros(na, bool)
    has_img[ci] = True
    del t
    print(f"articles and CLIP loaded, {time.time() - t0:.0f}s", flush=True)
    rankers = ["global best sellers", "own past articles", "own products, other colours", "own departments",
               "own product types", "new arrivals, own taste", "new arrivals, image", "mix", "mix 2"]
    agg = {r: {"first": [], "all": [], "hit": []} for r in rankers}
    desc = {"repeat article (bought before)": [], "same product, another colour": [], "own top-2 departments": [],
            "own top-2 product types": [], "own top index group (ladies / men / kids / divided / sport)": [],
            "new arrival, launched in the 28 days before T": [], "launched after T (cannot be shown at T)": [],
            "best seller (top 1% of the 28 days before T)": []}
    ncust = 0
    rng = np.random.default_rng(0)
    for d in x.dates:
        T = cp.day(d)
        z = np.load(os.path.join(HERE, ".cache", "dumps", f"{tag}_full_{d}_s0.npz"))
        ids, p = z["ids"], z["p_final"]
        trail = cp.trailing_spend(tx, T, ids).astype(np.float64)
        y, _ = cp._outcome(tx, T, ids)
        top = np.argsort(-p * trail, kind="mergesort")[:int(np.ceil(0.05 * len(ids)))]
        back = ids[top][y[top] == 0]                                 # on the list and came back
        if len(back) > x.max_customers:
            back = np.sort(rng.choice(back, x.max_customers, replace=False))
        back = np.sort(back)
        # market before T
        w7, w28 = tx.between(T - 7, T), tx.between(T - 28, T)
        u7 = np.bincount(np.searchsorted(aid, w7.art), minlength=na).astype(np.float64)
        u28 = np.bincount(np.searchsorted(aid, w28.art), minlength=na).astype(np.float64)
        glob = list(np.argsort(-u7, kind="mergesort")[:K])
        best1 = u28 >= np.quantile(u28[u28 > 0], 0.99)
        sold28 = np.nonzero(u28 > 0)[0]
        dept_top = top_by(u28[sold28], dept[sold28], 40)
        dept_top = {k: sold28[v] for k, v in dept_top.items()}
        pt_top = top_by(u28[sold28], ptype[sold28], 40)
        pt_top = {k: sold28[v] for k, v in pt_top.items()}
        prod_top = top_by(u28[sold28], prod[sold28], 10)
        prod_top = {k: sold28[v] for k, v in prod_top.items()}
        new = np.nonzero((first_sale >= T - 28) & (first_sale < T))[0]
        new_by_dept = top_by(u28[new], dept[new], 200)
        new_by_dept = {k: new[v] for k, v in new_by_dept.items()}
        new_img = new[has_img[new]]
        En = E[new_img]
        # history and outcome of the returners
        hw = tx.between(T - 365, T)
        pos = np.full(int(max(hw.cid.max(), back.max())) + 1, -1, np.int64)
        pos[back] = np.arange(len(back))
        hp = pos[np.minimum(hw.cid, len(pos) - 1)]
        k = (hw.cid < len(pos)) & (hp >= 0)
        h_c, h_a, h_d = hp[k], np.searchsorted(aid, hw.art[k]), hw.day[k].astype(np.int64)
        ow = tx.between(T, T + 56)
        op = pos[np.minimum(ow.cid, len(pos) - 1)]
        k2 = (ow.cid < len(pos)) & (op >= 0)
        o_c, o_a, o_d = op[k2], np.searchsorted(aid, ow.art[k2]), ow.day[k2].astype(np.int64)
        firstday = np.full(len(back), 1 << 20, np.int64)
        np.minimum.at(firstday, o_c, o_d)
        oh = np.lexsort((h_d, h_c))
        h_c, h_a, h_d = h_c[oh], h_a[oh], h_d[oh]
        hs = np.searchsorted(h_c, np.arange(len(back) + 1))
        oo = np.argsort(o_c, kind="stable")
        o_c, o_a, o_d = o_c[oo], o_a[oo], o_d[oo]
        os_ = np.searchsorted(o_c, np.arange(len(back) + 1))
        # taste vectors for the image ranker
        S = np.zeros((len(back), 512), np.float32)
        mi = has_img[h_a]
        hc_i, ha_i = h_c[mi], h_a[mi]
        for s in range(0, len(hc_i), 50_000):                       # chunked: no (rows x 512) temporary
            np.add.at(S, hc_i[s:s + 50_000], E[ha_i[s:s + 50_000]])
        S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-6)
        img_rank = []
        for s in range(0, len(back), 2000):
            sim = S[s:s + 2000] @ En.T
            img_rank.append(new_img[np.argsort(-sim, axis=1)[:, :K]])
        img_rank = np.vstack(img_rank) if len(new_img) else np.zeros((len(back), 0), np.int64)
        for i in range(len(back)):
            ha, hd = h_a[hs[i]:hs[i + 1]], h_d[hs[i]:hs[i + 1]]
            oa, od = o_a[os_[i]:os_[i + 1]], o_d[os_[i]:os_[i + 1]]
            if not len(oa):
                continue
            act_first = set(oa[od == firstday[i]].tolist())
            act_all = set(oa.tolist())
            # descriptive
            hist = set(ha.tolist())
            hprod = set(prod[ha].tolist())
            items = oa[od == firstday[i]]

            def topk(key, k):
                if not len(ha):
                    return set()
                c = np.bincount(key[ha])
                return set(np.argsort(-c)[:k].tolist())
            top2, top2t, top1g = topk(dept, 2), topk(ptype, 2), topk(igroup, 1)
            desc["repeat article (bought before)"].append(np.mean([a_ in hist for a_ in items]))
            desc["same product, another colour"].append(np.mean([(prod[a_] in hprod) and (a_ not in hist)
                                                                 for a_ in items]))
            desc["own top-2 departments"].append(np.mean([dept[a_] in top2 for a_ in items]))
            desc["own top-2 product types"].append(np.mean([ptype[a_] in top2t for a_ in items]))
            desc["own top index group (ladies / men / kids / divided / sport)"].append(
                np.mean([igroup[a_] in top1g for a_ in items]))
            desc["new arrival, launched in the 28 days before T"].append(
                np.mean((first_sale[items] >= T - 28) & (first_sale[items] < T)))
            desc["launched after T (cannot be shown at T)"].append(np.mean(first_sale[items] >= T))
            desc["best seller (top 1% of the 28 days before T)"].append(np.mean(best1[items]))
            # rankers
            L = {"global best sellers": glob}
            if len(ha):
                cnt = {}
                for a_, d_ in zip(ha, hd):
                    c0, l0 = cnt.get(a_, (0, 0))
                    cnt[a_] = (c0 + 1, max(l0, d_))
                own = [a_ for a_, _ in sorted(cnt.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))]
                L["own past articles"] = fill(own, glob)
                for nm, key, tbl in (("own departments", dept, dept_top), ("own product types", ptype, pt_top)):
                    kc = np.bincount(key[ha])
                    order = np.argsort(-kc)
                    order = order[kc[order] > 0][:4]
                    share = kc[order] / kc[order].sum()
                    slots = np.maximum(np.round(share * K).astype(int), 1)
                    lst = []
                    for kk, sl in zip(order, slots):
                        lst += list(tbl.get(int(kk), [])[:sl])
                    L[nm] = fill(lst, glob)
                cc = np.bincount(colour[ha])
                fav_col = set(np.argsort(-cc)[:2].tolist())
                lst = []
                for kk in np.argsort(-np.bincount(dept[ha]))[:3]:
                    cand = new_by_dept.get(int(kk), np.zeros(0, np.int64))
                    lst += [c for c in cand if colour[c] in fav_col][:4]
                L["new arrivals, own taste"] = fill(lst, L["own departments"])
                L["new arrivals, image"] = fill(list(img_rank[i]), glob)
                L["mix"] = fill(own[:4] + L["own departments"][:8], glob)
                # other colours of the customer's own products, still selling (units in the 28 days before T)
                variants = []
                for pr_ in dict.fromkeys(prod[np.array(own)]):
                    variants += [v for v in prod_top.get(int(pr_), []) if v not in hist][:2]
                L["own products, other colours"] = fill(variants, glob)
                L["mix 2"] = fill(own[:4] + variants[:4] + L["own departments"][:4], glob)
            else:
                for r in rankers[1:]:
                    L[r] = glob
            for r in rankers:
                agg[r]["first"].append(apk(act_first, L[r]))
                agg[r]["all"].append(apk(act_all, L[r]))
                agg[r]["hit"].append(len(act_first & set(L[r])) > 0)
            ncust += 1
        print(f"  {d}: {len(back)} returners on the list, {time.time() - t0:.0f}s", flush=True)
    say("# C62: what to show a lapsing customer who comes back" + (" (Villoid replica)" if tag == "villoid" else "")
        + "\n")
    say(f"Customers on the value-ranked retention list (top 5% by expected lost value) who bought again within 56 days;"
        f" {ncust:,} customers over {', '.join(x.dates)} (up to {x.max_customers:,} per date).\n")
    say("## What they buy on return (first return basket, share of items)\n")
    say("| type | share of items |\n|---|---|")
    for k_, v in desc.items():
        say(f"| {k_} | {np.mean(v):.1%} |")
    say("\n## Which 12 articles to show: MAP@12\n")
    say("| ranker | MAP@12, first return basket | MAP@12, all items in 56 days | at least one hit in the first basket |")
    say("|---|---|---|---|")
    for r in sorted(rankers, key=lambda r: -np.mean(agg[r]["first"])):
        say(f"| {r} | {np.mean(agg[r]['first']):.4f} | {np.mean(agg[r]['all']):.4f} | {np.mean(agg[r]['hit']):.1%} |")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")
    print(f"done in {time.time() - t0:.0f}s, peak {max(cp._PEAK[0], cp._rss_gb()):.2f} GB")


if __name__ == "__main__":
    main()
