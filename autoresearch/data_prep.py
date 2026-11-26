"""One-time, shared data prep for every H&M autoresearch harness.

Reads the three Kaggle CSVs and writes compact parquet files to ~/.cache/hm/:

  transactions.parquet   t_dat (date), cid int32, article_id int32, price float32, sales_channel_id int8
  articles.parquet       article_id int32 + all attribute columns
  customers.parquet      cid int32 + all customer columns except the hash
  customer_ids.parquet   cid int32 -> customer_id hash (only needed for a Kaggle submission)

cid is the row order of customers.csv, the same compact key the exploration notebook uses.
Harnesses (hm_prepare.py, early_prepare.py, ...) read these files and never the CSVs.

Usage: .venv/bin/python autoresearch/data_prep.py [--data-dir data] [--out ~/.cache/hm]
"""
import argparse
import os
import time

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("HM_DATA_DIR", "data"))
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/hm"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    customers = pd.read_csv(os.path.join(args.data_dir, "customers.csv"))
    customers.insert(0, "cid", np.arange(len(customers), dtype="int32"))
    customers[["cid", "customer_id"]].to_parquet(os.path.join(args.out, "customer_ids.parquet"), index=False)
    key = pd.Series(customers["cid"].values, index=customers["customer_id"].values)
    customers.drop(columns=["customer_id"]).to_parquet(os.path.join(args.out, "customers.parquet"), index=False)

    articles = pd.read_csv(os.path.join(args.data_dir, "articles.csv"), dtype={"article_id": "int32"})
    articles.to_parquet(os.path.join(args.out, "articles.parquet"), index=False)

    tx = pd.read_csv(
        os.path.join(args.data_dir, "transactions_train.csv"),
        dtype={"article_id": "int32", "price": "float32", "sales_channel_id": "int8"},
        parse_dates=["t_dat"],
    )
    tx["cid"] = tx["customer_id"].map(key).astype("int32")
    tx = tx[["t_dat", "cid", "article_id", "price", "sales_channel_id"]]
    tx.to_parquet(os.path.join(args.out, "transactions.parquet"), index=False)

    assert len(tx) == 31_788_324, len(tx)
    print(f"wrote {args.out}: {len(tx):,} transactions, {len(articles):,} articles, "
          f"{len(customers):,} customers in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
