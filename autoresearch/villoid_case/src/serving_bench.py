"""Time LightGBM scoring for a ranker with the same shape as the H&M system's (the Kaggle-submitted B23c).

Shape: LambdaRank, 300 trees, 63 leaves, 43 float32 features, about 226 candidates per customer.
The data is synthetic (the trained model was not saved), with labels that depend on the features so that trees grow
to full size. Prediction time depends on the number of trees and their depth, not on what the features mean.

Run: .venv/bin/python -I autoresearch/villoid_case/src/serving_bench.py
"""
import json
import os
import platform
import statistics
import tempfile
import time

import lightgbm as lgb
import numpy as np

N_FEAT, PER_CUST, TREES, LEAVES = 43, 226, 300, 63
rng = np.random.default_rng(0)


def data(n_cust):
    X = rng.standard_normal((n_cust * PER_CUST, N_FEAT), dtype=np.float32)
    w = rng.standard_normal(N_FEAT).astype(np.float32)
    s = X @ w + 0.5 * np.sin(3 * X[:, 0]) * X[:, 1] + rng.standard_normal(len(X)).astype(np.float32)
    y = (s > np.quantile(s, 0.97)).astype(np.int32)   # about 3% positives, as in the real training rows
    return X, y


Xtr, ytr = data(6000)                                 # 1.36M training rows
t = time.perf_counter()
ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=TREES, learning_rate=0.05, num_leaves=LEAVES,
                        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                        num_threads=5, seed=42, deterministic=True, verbose=-1)
ranker.fit(Xtr, ytr, group=[PER_CUST] * 6000)
fit_s = time.perf_counter() - t
booster = ranker.booster_
leaves = [t["num_leaves"] for t in booster.dump_model()["tree_info"]]
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "m.txt")
    booster.save_model(p)
    model_mb = os.path.getsize(p) / 1e6

out = {"machine": platform.machine(), "cpu_count": os.cpu_count(), "trees": booster.num_trees(),
       "mean_leaves": float(np.mean(leaves)), "features": N_FEAT, "fit_seconds_1p36M_rows_5_threads": round(fit_s, 1),
       "model_mb": round(model_mb, 2)}

# batch throughput: one Kaggle-sized chunk of 40,000 customers (about 9M rows)
Xb, _ = data(40_000)
for threads in (1, 5):
    booster.predict(Xb[:100_000], num_threads=threads)   # warm up
    t = time.perf_counter()
    booster.predict(Xb, num_threads=threads)
    s = time.perf_counter() - t
    out[f"batch_{threads}_threads"] = {"rows": len(Xb), "seconds": round(s, 2),
                                       "us_per_row_per_core": round(s * threads / len(Xb) * 1e6, 3),
                                       "ms_per_customer_per_core": round(s * threads / 40_000 * 1e3, 3)}

# latency: one customer's 226 candidates, scored alone on one thread
Xc, _ = data(1)
for _ in range(50):
    booster.predict(Xc, num_threads=1)
lat = []
for _ in range(2000):
    t = time.perf_counter()
    booster.predict(Xc, num_threads=1)
    lat.append((time.perf_counter() - t) * 1e3)
lat.sort()
out["single_customer_ms"] = {"median": round(statistics.median(lat), 3), "p95": round(lat[int(0.95 * len(lat))], 3),
                             "p99": round(lat[int(0.99 * len(lat))], 3)}
print(json.dumps(out, indent=2))
