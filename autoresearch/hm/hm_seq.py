"""Client for the SASRec model (hm_seq_model.py), which runs in a spawned child process.

PyTorch and LightGBM each bring their own libomp on this Mac; in one process LightGBM-first segfaults torch and
torch-first deadlocks LightGBM. So the parent never imports torch. The child loads its own copy of the transactions
strictly before the holdout start it is given (3 columns, SEQ_HIST_DAYS back) and refuses any request for a later day.
"""
import multiprocessing as mp
import os
import traceback

import numpy as np
import pandas as pd

SEQ_HIST_DAYS = 400    # must cover SEQ_BASE_DAYS + the label weeks


def _worker(conn, seeds, article_ids):
    """One model per seed. Customer states and item vectors come back concatenated across models, so a dot product
    in the parent is the sum of the per-model scores."""
    import hm_seq_model as M
    tx = hs = None
    ms = []
    while True:
        cmd, arg = conn.recv()
        try:
            if cmd == "quit":
                conn.send(("ok", None))
                return
            if cmd == "holdout":
                hs = arg
                path = os.path.expanduser(os.environ.get("HM_CACHE", "~/.cache/hm") + "/transactions.parquet")
                tx = pd.read_parquet(path, columns=["t_dat", "cid", "article_id"],
                                     filters=[("t_dat", ">=", (hs - pd.Timedelta(days=SEQ_HIST_DAYS)).date()),
                                              ("t_dat", "<", hs.date())])
                tx["t_dat"] = pd.to_datetime(tx["t_dat"])
                tx = tx[tx["t_dat"] < hs].reset_index(drop=True)
                out = len(tx)
            elif cmd == "model_at":
                assert arg <= hs
                ms = [M.model_at(tx, article_ids, arg, s) for s in seeds]
                out = None
            elif cmd == "step":
                assert arg + pd.Timedelta(days=7) <= hs
                for m in ms:
                    m.step_week(tx, arg)
                out = None
            elif cmd == "cust":
                cids, t0 = arg
                assert t0 <= hs
                t = tx[tx["cid"].isin(cids)]          # customers first: avoids copying the whole history
                t = t[t["t_dat"] < t0]
                res = [m.customer_vectors(t, None) for m in ms]
                del t
                out = (res[0][0].index.to_numpy(), np.hstack([r[1] for r in res]))
            elif cmd == "items":
                out = np.hstack([m.item_matrix() for m in ms])
            elif cmd == "rss":
                import resource
                out = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # bytes on macOS
            else:
                raise ValueError(cmd)
            conn.send(("ok", out))
        except Exception:
            conn.send(("err", traceback.format_exc()))


class SeqClient:
    def __init__(self, article_ids, seeds):
        self.ids = pd.Index(np.asarray(article_ids, dtype="int32"))
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, list(seeds), self.ids.to_numpy()), daemon=True)
        self.proc.start()
        self.hs = None

    def _call(self, cmd, arg=None):
        self.conn.send((cmd, arg))
        st, out = self.conn.recv()
        if st != "ok":
            raise RuntimeError("seq worker failed:\n" + out)
        return out

    def set_holdout(self, hs):
        if self.hs != hs:
            self._call("holdout", hs)
            self.hs = hs

    def model_at(self, day):
        self._call("model_at", day)

    def step_week(self, t):
        self._call("step", t)

    def customer_vectors(self, cids, t0):
        ucode, H = self._call("cust", (np.asarray(cids, dtype="int32"), t0))
        return pd.Series(np.arange(len(ucode)), index=ucode), H

    def item_matrix(self):
        return self._call("items")

    def child_rss_gb(self):
        return self._call("rss")

    def scores(self, cids, aids, cust_row, H, E, chunk=250_000):
        # each block gathers (chunk x models*d) float32 twice: 2M rows x 384 was ~3 GB per gather
        out = np.full(len(cids), np.nan, dtype="float32")
        for st in range(0, len(cids), chunk):
            ri = cust_row.reindex(cids[st:st + chunk]).to_numpy()
            ii = self.ids.get_indexer(aids[st:st + chunk]) + 1
            ok = ~np.isnan(ri) & (ii > 0)
            out[st:st + chunk][ok] = np.einsum("ij,ij->i", H[ri[ok].astype(int)], E[ii[ok]])
        return out

    def nearest(self, cust_row, H, E, pool_ids, n, chunk=5000):
        # 5000 x 8000 pool: 160 MB of scores + 320 MB of argpartition indices per block (20000 peaked the parent at 6.4 GB)
        pool_ids = np.asarray(pool_ids)
        pi = self.ids.get_indexer(pool_ids) + 1
        pool_ids = pool_ids[pi > 0]
        P = E[pi[pi > 0]]
        ucode = cust_row.index.to_numpy()
        oc, oa, orr, mg, ent = [], [], [], [], []
        for st in range(0, len(ucode), chunk):
            sc = H[st:st + chunk] @ P.T
            top = np.argpartition(-sc, n, axis=1)[:, :n]
            ts = np.take_along_axis(sc, top, axis=1)
            order = np.argsort(-ts, axis=1)
            top = np.take_along_axis(top, order, axis=1)
            ts = np.take_along_axis(ts, order, axis=1)
            # customer-level confidence of the summed SASRec scores over the pool
            mg.append(ts[:, 0] - ts[:, min(11, n - 1)])                    # top-1 minus 12th score
            mx = ts[:, 0]
            e = np.exp(sc - mx[:, None])
            z = e.sum(axis=1)
            ent.append(np.log(z) - (e * (sc - mx[:, None])).sum(axis=1) / z)  # softmax entropy over the pool
            del e
            oc.append(np.repeat(ucode[st:st + chunk], n))
            oa.append(pool_ids[top].ravel())
            orr.append(np.tile(np.arange(n, dtype="float32"), len(top)))
        self.last_conf = pd.DataFrame({"c_seq_margin": np.concatenate(mg).astype("float32"),
                                       "c_seq_entropy": np.concatenate(ent).astype("float32")}, index=ucode)
        return pd.DataFrame({"cid": np.concatenate(oc).astype("int32"),
                             "article_id": np.concatenate(oa).astype("int32"),
                             "seq_rank": np.concatenate(orr)})


_client = None


def client(article_ids, seeds):
    global _client
    if _client is None:
        _client = SeqClient(article_ids, seeds)
    return _client
