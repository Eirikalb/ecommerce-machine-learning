"""Small SASRec-style next-purchase model on MPS. Item vector = learned embedding + linear map of the CLIP vector,
so items never seen in training still get a sensible vector. Trained once per holdout on data before the oldest label
week, then fine-tuned one week at a time, so every week's features only use data strictly before that week."""
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import hm_clip

SEQ_L = 32
SEQ_D = 96
SEQ_EPOCHS = 3
SEQ_BASE_DAYS = 365    # history used for the base fit (and as context for the weekly fine-tunes)
SEQ_BATCH = 1024
SEQ_NEG = 2048
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


_snapshots = {}   # (seed, day) -> (model state, optimizer state, rng state, origin), fitted on data before day


def _copy_state(sd):
    if isinstance(sd, torch.Tensor):
        return sd.detach().to("cpu", copy=True)
    if isinstance(sd, dict):
        return {k: _copy_state(v) for k, v in sd.items()}
    if isinstance(sd, list):
        return [_copy_state(v) for v in sd]
    return sd


SEQ_VERSION = "v1"       # bump whenever the model or training code changes: it keys the disk cache
DISK_DIR = os.path.expanduser("~/.cache/hm/seq_snapshots")


FT_MODE = "wa"           # weekly fine-tune: "ar" next-item within the week, "wa" week-ahead (state at week start
                         # predicts every item bought that week, which is how the model is used at inference)
FT_EPOCHS = 2
BASE_WA_WEEKS = 16       # after the next-item base fit, week-ahead passes over this many weeks before the origin
WA_LOGQ = False          # logQ correction in the week-ahead loss. Off, sampled softmax learns ~ log p(i) - log q(i),
                         # i.e. scores with popularity^WA_QPOW taken out (B17a: that helped)
WA_QPOW = 0.75
WA_CUST_W = True         # week-ahead pair weight 1 / (customer's items that week), like MAP's per-customer average
WA_DAY_TAU = 0.0      # in-week recency weight exp(-day / tau) on week-ahead pairs, 0 = off


def _disk_path(seed, origin, day):
    cfg = f"{SEQ_VERSION}_L{SEQ_L}_d{SEQ_D}_e{SEQ_EPOCHS}_b{SEQ_BASE_DAYS}_bs{SEQ_BATCH}_n{SEQ_NEG}_s{seed}"
    if BASE_WA_WEEKS:
        cfg += f"_bwa{BASE_WA_WEEKS}x{FT_EPOCHS}"
        if not WA_LOGQ:
            cfg += "nlq" + ("" if WA_QPOW == 0.75 else f"{WA_QPOW}")
        if WA_CUST_W:
            cfg += "_cw"
        if WA_DAY_TAU:
            cfg += f"_dt{WA_DAY_TAU:g}"
    if day != origin and FT_MODE != "ar":   # the base snapshot doesn't depend on the fine-tune mode
        cfg += f"_ft{FT_MODE}{FT_EPOCHS}"
    return os.path.join(DISK_DIR, f"{cfg}_o{origin.date()}_t{day.date()}.pt")


def model_at(tx, article_ids, day, seed):
    """A SeqModel fitted only on tx rows before `day`. Reuses the latest cached snapshot from an earlier day (a
    multiple of 7 days back) and fine-tunes it forward one week at a time; else fits a base model. Every snapshot
    is also kept on disk, keyed by config, chain origin (base day) and day, so a later run skips the training."""
    m = SeqModel(article_ids, seed)
    prior = [d for (s, d) in _snapshots if s == seed and d <= day and (day - d).days % 7 == 0]
    if prior:
        d = max(prior)
        st = _snapshots[(seed, d)]
        if st[0] == "disk":
            m.origin = st[1]
            m.load_disk(d)
        else:
            m.origin = st[3]
            m.load(st)
        while d < day:
            m.step_week(tx, d)
            d = d + pd.Timedelta(days=7)
    else:
        # a cached snapshot for this day from a chain that started up to 8 weeks earlier (e.g. the val chain,
        # origin 08-05, when a screen only needs the last week): same leak guarantee, it saw only rows before `day`.
        # Only when this run's own chain (origin = day) has no snapshot: B26 found the Kaggle job's origin-07-29
        # chain first and ran on a different SASRec chain than B24a.
        if not os.path.exists(_disk_path(seed, day, day)):
            for k in range(1, 9):
                m.origin = day - pd.Timedelta(days=7 * k)
                if os.path.exists(_disk_path(seed, m.origin, day)):
                    m.load_disk(day)
                    m.snapshot(day)
                    return m
        m.origin = day
        if not m.load_disk(day):
            # the week-ahead pretraining is checkpointed after every week (`.pre<k>`), so a run cut off by a
            # timeout resumes instead of starting over
            final = _disk_path(seed, m.origin, day)
            start = BASE_WA_WEEKS
            for k in range(1, BASE_WA_WEEKS + 1):           # smallest k = most weeks done
                if os.path.exists(f"{final}.pre{k}"):
                    st = torch.load(f"{final}.pre{k}", weights_only=False)
                    m.load(st[:3])
                    torch.set_rng_state(st[3])
                    if DEV.type == "mps" and st[4] is not None:
                        torch.mps.set_rng_state(st[4])
                    del st
                    start = k - 1
                    print(f"  seq pretraining resumed after week {k}", flush=True)
                    break
            else:
                if not m.load_base_ar(day):
                    m.fit(tx[(tx["t_dat"] >= day - pd.Timedelta(days=SEQ_BASE_DAYS)) & (tx["t_dat"] < day)], SEQ_EPOCHS)
            for k in range(start, 0, -1):     # oldest first; week k ends before `day`
                t = day - pd.Timedelta(days=7 * k)
                part = tx[(tx["t_dat"] >= t - pd.Timedelta(days=SEQ_BASE_DAYS)) & (tx["t_dat"] < t + pd.Timedelta(days=7))]
                for _ in range(FT_EPOCHS):
                    m.fit_week_ahead(part, t)
                m._ensure_opt()
                torch.save(m._state()[:3] + (torch.get_rng_state(),
                                             torch.mps.get_rng_state() if DEV.type == "mps" else None),
                           f"{final}.pre{k}.tmp")
                os.replace(f"{final}.pre{k}.tmp", f"{final}.pre{k}")
                if os.path.exists(f"{final}.pre{k + 1}"):
                    os.remove(f"{final}.pre{k + 1}")
            m.save_disk(day)
            for k in range(1, BASE_WA_WEEKS + 1):
                if os.path.exists(f"{final}.pre{k}"):
                    os.remove(f"{final}.pre{k}")
    m.snapshot(day)
    return m


class SASRec(nn.Module):
    def __init__(self, clip_mat, d=SEQ_D, L=SEQ_L):
        super().__init__()
        n = clip_mat.shape[0]
        self.item = nn.Embedding(n, d, padding_idx=0)
        nn.init.normal_(self.item.weight, std=0.01)
        self.register_buffer("clip", torch.from_numpy(clip_mat))
        self.proj = nn.Linear(clip_mat.shape[1], d, bias=False)
        self.pos = nn.Embedding(L, d)
        layer = nn.TransformerEncoderLayer(d, nhead=2, dim_feedforward=2 * d, dropout=0.2, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.register_buffer("causal", torch.triu(torch.full((L, L), float("-inf")), diagonal=1))

    def item_vecs(self, idx=None):
        if idx is None:
            return self.item.weight + self.proj(self.clip)
        return self.item(idx) + self.proj(self.clip[idx])

    def forward(self, seq):
        # no key padding mask: left pads carry only the position vector and act as start tokens (a padding mask
        # makes all-pad query rows NaN, which then leaks through the next layer)
        x = self.item_vecs(seq) + self.pos.weight[None, :seq.shape[1]]
        h = self.enc(x, mask=self.causal[:seq.shape[1], :seq.shape[1]])
        return self.norm(h)


class SeqModel:
    def __init__(self, article_ids, seed):
        items, Z = hm_clip.clip_vectors()
        self.ids = pd.Index(np.asarray(article_ids, dtype="int32"))
        clip_mat = np.zeros((len(self.ids) + 1, Z.shape[1]), dtype="float32")
        ii = items.get_indexer(self.ids)
        clip_mat[1:][ii >= 0] = Z[ii[ii >= 0]]
        torch.manual_seed(seed)
        self.seed = seed
        self.origin = None
        self._opt_path = None
        self.rng = np.random.default_rng(seed)
        self.model = SASRec(clip_mat).to(DEV)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=2e-3, weight_decay=1e-4)
        self.q = None

    def _sequences(self, tx_part, customers=None):
        """Left-padded (n, L) int64 index matrix of each customer's last L purchases (by day), plus the cid array."""
        t = tx_part if customers is None else tx_part[tx_part["cid"].isin(customers)]
        t = t[["cid", "t_dat", "article_id"]].sort_values(["cid", "t_dat"], kind="stable")
        idx = self.ids.get_indexer(t["article_id"].to_numpy()) + 1
        cid = t["cid"].to_numpy()
        keep = idx > 0
        idx, cid = idx[keep], cid[keep]
        ucode, start, counts = np.unique(cid, return_index=True, return_counts=True)
        pos_from_end = (start + counts)[np.searchsorted(ucode, cid)] - np.arange(len(cid)) - 1
        m = pos_from_end < SEQ_L
        S = np.zeros((len(ucode), SEQ_L), dtype="int32")
        S[np.searchsorted(ucode, cid[m]), SEQ_L - 1 - pos_from_end[m]] = idx[m]
        return ucode, S

    def _set_q(self, tx_part, power=0.75):
        cnt = np.bincount(self.ids.get_indexer(tx_part["article_id"].to_numpy()) + 1, minlength=len(self.ids) + 1)
        cnt = cnt.astype("float64")
        cnt[0] = 0
        p = (cnt + 1.0) ** power
        p[0] = 0
        self.q = p / p.sum()
        self.logq = torch.from_numpy(np.log(self.q + 1e-12).astype("float32")).to(DEV)

    def fit(self, tx_part, epochs, min_target_day=None):
        """Next-item training on sequences built from tx_part. With min_target_day only targets on or after that day
        are scored (used by the weekly fine-tune, so older positions are not refit)."""
        t_start = time.monotonic()
        self._ensure_opt()
        self._set_q(tx_part)
        t = tx_part[["cid", "t_dat", "article_id"]]
        if min_target_day is not None:
            t = t[t["cid"].isin(t.loc[t["t_dat"] >= min_target_day, "cid"].unique())]
        ucode, S = self._sequences_with_days(t, min_target_day)
        n = len(S)
        self.model.train()
        tot = 0.0
        steps = 0
        for _ in range(epochs):
            perm = self.rng.permutation(n)
            for st in range(0, n, SEQ_BATCH):
                b = perm[st:st + SEQ_BATCH]
                seq = torch.from_numpy(S[b].astype("int64")).to(DEV)
                inp, tgt = seq[:, :-1], seq[:, 1:]
                if min_target_day is not None:
                    w = torch.from_numpy(self._new[b][:, 1:]).to(DEV)
                    valid = (tgt > 0) & (inp > 0) & w
                else:
                    valid = (tgt > 0) & (inp > 0)
                if not bool(valid.any()):
                    continue
                h = self.model(inp)[valid]
                tg = tgt[valid]
                neg = torch.from_numpy(self.rng.choice(len(self.q), size=SEQ_NEG, p=self.q)).to(DEV)
                E = self.model.item_vecs()
                lp = (h * E[tg]).sum(-1, keepdim=True) - self.logq[tg][:, None]
                ln = h @ E[neg].T - self.logq[neg][None, :]
                ln = ln.masked_fill(neg[None, :] == tg[:, None], float("-inf"))
                logits = torch.cat([lp, ln], dim=1)
                loss = nn.functional.cross_entropy(logits, torch.zeros(len(tg), dtype=torch.long, device=DEV))
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                tot += float(loss.detach())
                steps += 1
        print(f"  seq fit: {n:,} seqs, {steps} steps, loss {tot / max(steps, 1):.3f}, "
              f"{time.monotonic() - t_start:.0f}s", flush=True)
        del S, t
        self._new = None
        if DEV.type == "mps":
            torch.mps.empty_cache()

    def step_week(self, tx, t):
        """Fine-tune on the week starting t (targets in [t, t+7), context from before): afterwards the model has
        seen data before t + 7 days."""
        nxt = t + pd.Timedelta(days=7)
        if self.load_disk(nxt):
            return
        part = tx[(tx["t_dat"] >= t - pd.Timedelta(days=SEQ_BASE_DAYS)) & (tx["t_dat"] < nxt)]
        if FT_MODE == "wa":
            for _ in range(FT_EPOCHS):
                self.fit_week_ahead(part, t)
        else:
            self.fit(part, 1, min_target_day=t)
        self.save_disk(nxt)

    def fit_week_ahead(self, part, t):
        """One epoch: the hidden state after each customer's purchases before t scores every item they bought in
        [t, t + 7) (sampled softmax per (customer, item) pair)."""
        t_start = time.monotonic()
        self._ensure_opt()
        self._set_q(part[part["t_dat"] >= t - pd.Timedelta(days=28)], WA_QPOW)
        wk = part.loc[part["t_dat"] >= t, ["cid", "article_id"]].drop_duplicates()
        ctx = part[(part["t_dat"] < t) & part["cid"].isin(wk["cid"].unique())]
        ucode, S = self._sequences(ctx, None)
        del ctx
        r = np.searchsorted(ucode, wk["cid"].to_numpy())
        r = np.minimum(r, len(ucode) - 1)
        tg = self.ids.get_indexer(wk["article_id"].to_numpy()) + 1
        ok = (ucode[r] == wk["cid"].to_numpy()) & (tg > 0)
        pr, pt = r[ok], tg[ok]
        n = len(ucode)
        # MAP weights customers equally: optionally weight each pair by 1 / (customer's pairs that week)
        pw = (1.0 / np.bincount(pr, minlength=n)[pr]).astype("float32") if WA_CUST_W else np.ones(len(pr), "float32")
        if WA_DAY_TAU:
            # in-week recency: items bought sooner after the cutoff t count more, exp(-day / tau)
            first = part.loc[part["t_dat"] >= t].groupby(["cid", "article_id"], as_index=False)["t_dat"].min()
            dd = wk.merge(first, on=["cid", "article_id"], how="left")["t_dat"]
            day = (dd - t).dt.days.to_numpy()[ok]
            pw = (pw * np.exp(-day / WA_DAY_TAU)).astype("float32")
            del first, dd, day
        self.model.train()
        tot, steps = 0.0, 0
        perm = self.rng.permutation(n)
        inv = np.empty(n, dtype=np.int64)
        for st in range(0, n, SEQ_BATCH):
            b = perm[st:st + SEQ_BATCH]
            sel = np.isin(pr, b)
            if not sel.any():
                continue
            inv[b] = np.arange(len(b))
            loc = torch.from_numpy(inv[pr[sel]]).to(DEV)
            tgt = torch.from_numpy(pt[sel].astype("int64")).to(DEV)
            h = self.model(torch.from_numpy(S[b].astype("int64")).to(DEV))[:, -1][loc]
            neg = torch.from_numpy(self.rng.choice(len(self.q), size=SEQ_NEG, p=self.q)).to(DEV)
            E = self.model.item_vecs()
            lq = self.logq if WA_LOGQ else torch.zeros_like(self.logq)
            lp = (h * E[tgt]).sum(-1, keepdim=True) - lq[tgt][:, None]
            ln = h @ E[neg].T - lq[neg][None, :]
            ln = ln.masked_fill(neg[None, :] == tgt[:, None], float("-inf"))
            ce = nn.functional.cross_entropy(torch.cat([lp, ln], dim=1),
                                             torch.zeros(len(tgt), dtype=torch.long, device=DEV), reduction="none")
            w = torch.from_numpy(pw[sel]).to(DEV)
            loss = (ce * w).sum() / w.sum()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            tot += float(ce.detach().mean())          # unweighted, so the screen stays comparable
            steps += 1
        print(f"  seq week-ahead fit: {n:,} customers, {len(pr):,} pairs, {steps} steps, loss "
              f"{tot / max(steps, 1):.3f}, {time.monotonic() - t_start:.0f}s", flush=True)
        if DEV.type == "mps":
            torch.mps.empty_cache()

    def _state(self):
        return (_copy_state(self.model.state_dict()), _copy_state(self.opt.state_dict()),
                self.rng.bit_generator.state, self.origin)

    def load(self, st):
        self.model.load_state_dict(st[0])
        self.opt.load_state_dict(st[1])
        self.rng.bit_generator.state = st[2]
        self._opt_path = None

    def _ensure_opt(self):
        """The AdamW state is only read from disk when training actually runs (inference-only runs skip ~80 MB per
        model per snapshot)."""
        if getattr(self, "_opt_path", None):
            self.opt.load_state_dict(torch.load(self._opt_path, weights_only=False)[1])
            self._opt_path = None

    def save_disk(self, day):
        self._ensure_opt()
        os.makedirs(DISK_DIR, exist_ok=True)
        p = _disk_path(self.seed, self.origin, day)
        torch.save(self._state()[:3], p + ".tmp")
        os.replace(p + ".tmp", p)

    def load_base_ar(self, day):
        """Reuse a cached next-item-only base snapshot (same settings, no week-ahead passes) when there is one."""
        global BASE_WA_WEEKS
        keep = BASE_WA_WEEKS
        BASE_WA_WEEKS = 0
        try:
            return self.load_disk(day)
        finally:
            BASE_WA_WEEKS = keep

    def load_disk(self, day):
        p = _disk_path(self.seed, self.origin, day)
        if not os.path.exists(p):
            return False
        st = torch.load(p, weights_only=False)
        self.model.load_state_dict(st[0])
        self.rng.bit_generator.state = st[2]
        self._opt_path = p                       # optimizer state loaded lazily, see _ensure_opt
        del st
        print(f"  seq snapshot {day.date()} loaded from disk", flush=True)
        return True

    def snapshot(self, day):
        # keep a reference to the disk copy instead of a second in-memory copy of model + optimizer state
        if os.path.exists(_disk_path(self.seed, self.origin, day)):
            _snapshots[(self.seed, day)] = ("disk", self.origin)
        else:
            self._ensure_opt()
            _snapshots[(self.seed, day)] = self._state()
        for k in sorted(k for k in _snapshots if k[0] == self.seed)[:-2]:
            del _snapshots[k]

    def _sequences_with_days(self, t, min_target_day):
        t = t.sort_values(["cid", "t_dat"], kind="stable")
        idx = self.ids.get_indexer(t["article_id"].to_numpy()) + 1
        cid = t["cid"].to_numpy()
        new = (t["t_dat"] >= min_target_day).to_numpy() if min_target_day is not None else np.ones(len(t), bool)
        keep = idx > 0
        idx, cid, new = idx[keep], cid[keep], new[keep]
        ucode, start, counts = np.unique(cid, return_index=True, return_counts=True)
        row = np.searchsorted(ucode, cid)
        pos_from_end = (start + counts)[row] - np.arange(len(cid)) - 1
        m = pos_from_end < SEQ_L + 1
        S = np.zeros((len(ucode), SEQ_L + 1), dtype="int32")
        N = np.zeros((len(ucode), SEQ_L + 1), dtype=bool)
        S[row[m], SEQ_L - pos_from_end[m]] = idx[m]
        N[row[m], SEQ_L - pos_from_end[m]] = new[m]
        self._new = N
        return ucode, S

    @torch.no_grad()
    def customer_vectors(self, past, customers):
        """(pd.Series cid -> row, float32 matrix of last hidden states) for customers with any purchase in past."""
        self.model.eval()
        ucode, S = self._sequences(past, customers)
        out = []
        for st in range(0, len(S), 4096):
            h = self.model(torch.from_numpy(S[st:st + 4096].astype("int64")).to(DEV))[:, -1]
            out.append(h.float().cpu().numpy())
        H = np.concatenate(out) if out else np.zeros((0, SEQ_D), dtype="float32")
        if DEV.type == "mps":
            torch.mps.empty_cache()
        return pd.Series(np.arange(len(ucode)), index=ucode), H

    @torch.no_grad()
    def item_matrix(self):
        self.model.eval()
        return self.model.item_vecs().float().cpu().numpy()

    def scores(self, cids, aids, cust_row, H, E, chunk=2_000_000):
        out = np.full(len(cids), np.nan, dtype="float32")
        for st in range(0, len(cids), chunk):
            ri = cust_row.reindex(cids[st:st + chunk]).to_numpy()
            ii = self.ids.get_indexer(aids[st:st + chunk]) + 1
            ok = ~np.isnan(ri) & (ii > 0)
            out[st:st + chunk][ok] = np.einsum("ij,ij->i", H[ri[ok].astype(int)], E[ii[ok]])
        return out

    def nearest(self, cust_row, H, E, pool_ids, n, chunk=20000):
        pool_ids = np.asarray(pool_ids)
        pi = self.ids.get_indexer(pool_ids) + 1
        pool_ids = pool_ids[pi > 0]
        P = E[pi[pi > 0]]
        ucode = cust_row.index.to_numpy()
        oc, oa, orr = [], [], []
        for st in range(0, len(ucode), chunk):
            sc = H[st:st + chunk] @ P.T
            top = np.argpartition(-sc, n, axis=1)[:, :n]
            ts = np.take_along_axis(sc, top, axis=1)
            top = np.take_along_axis(top, np.argsort(-ts, axis=1), axis=1)
            oc.append(np.repeat(ucode[st:st + chunk], n))
            oa.append(pool_ids[top].ravel())
            orr.append(np.tile(np.arange(n, dtype="float32"), len(top)))
        return pd.DataFrame({"cid": np.concatenate(oc).astype("int32"),
                             "article_id": np.concatenate(oa).astype("int32"),
                             "seq_rank": np.concatenate(orr)})
