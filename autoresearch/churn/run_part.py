"""Run a full evaluation in chunks of windows so each foreground call stays under ~590 s, then combine.
Uses churn_prepare's own evaluate / _log unchanged (the harness file is not edited).

  run_part.py part <tag> <window> [<window> ...] [--dump-tag best]
                                                      evaluate those test windows, save to .cache/parts/<tag>_<w>.pkl
  run_part.py combine <tag> --bet B --desc D --status S [--ci-free]   log all 6 windows as one full row
"""
import argparse
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

PARTS = os.path.join(HERE, ".cache", "parts")


def part(tag, windows, seed=0, ci=False, mode="full", dump_tag=""):
    os.makedirs(PARTS, exist_ok=True)
    cp.SEED = seed                                   # Ctx reads the module global; _log writes it too
    cp._watchdog(585)
    import churn_train
    if dump_tag:                                     # e.g. "best": the dumps economics.py / playbook.py read
        churn_train.DUMP_TAG = dump_tag
    (cp.SCREEN_DATES if mode == "screen" else cp.TEST_DATES)[:] = windows
    res = cp.evaluate(mode, churn_train.fit_predict, with_baselines=True, ci=ci)
    if ci:
        cp._write_ci(res, mode, tag)
    peak = max(cp._PEAK[0], cp._rss_gb())
    for r in res:
        r["peak"] = peak
        pickle.dump(r, open(os.path.join(PARTS, f"{tag}_{r['window']}.pkl"), "wb"))
    print(f"part done: {windows} peak {peak:.2f} GB, {time.time() - cp._T0[0]:.0f}s")


def combine(tag, bet, desc, status, seed=0, mode="full"):
    cp.SEED = seed
    dates = (["2019-12-17", "2020-06-02"] if mode == "screen" else
             ["2019-10-22", "2019-12-17", "2020-02-11", "2020-04-07", "2020-06-02", "2020-07-28"])
    res = []
    for d in dates:
        f = os.path.join(PARTS, f"{tag}_{d}.pkl")
        if not os.path.exists(f):
            raise SystemExit(f"missing part {f}")
        res.append(pickle.load(open(f, "rb")))
    cp._PEAK[0] = max(r["peak"] for r in res)
    cp._T0[0] = time.time() - sum(r["wall_s"] for r in res)
    for r in res:
        print(f"  {r['window']}: ap {r['ap']:.6f}  auc {r['roc_auc']:.4f}  ws {r['worth_saving']:.4f}  "
              f"vsp {r['value_spearman']:.4f}  d_rec {r['ap'] - r['ap_recency']:+.4f}")
    cp._summary(res, mode)
    cp._log(res, mode, bet, status, desc)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["part", "combine"])
    a.add_argument("tag")
    a.add_argument("windows", nargs="*")
    a.add_argument("--bet", default="")
    a.add_argument("--desc", default="")
    a.add_argument("--status", default="discard")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--ci", action="store_true")
    a.add_argument("--mode", default="full", choices=["full", "screen"])
    a.add_argument("--dump-tag", default="", help="name for the prediction dumps (default: churn_train's 'exp')")
    x = a.parse_args()
    if x.cmd == "part":
        part(x.tag, x.windows, x.seed, x.ci, x.mode, x.dump_tag)
    else:
        combine(x.tag, x.bet, x.desc, x.status, x.seed, x.mode)


if __name__ == "__main__":
    main()
