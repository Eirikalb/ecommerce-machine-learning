"""Screening run without an env-var prefix: sets HM_SAMPLE (default 0.1) and runs hm_train.py as __main__.

usage: screen.py [sample=0.1] [seed]
The harness then scores a fixed customer sample on the last val week only. The body is under the main guard
because the spawned SASRec worker re-imports the main module.
"""
import os
import runpy
import sys

if __name__ == "__main__":
    os.environ["HM_SAMPLE"] = sys.argv[1] if len(sys.argv) > 1 else "0.1"
    if len(sys.argv) > 2:
        os.environ["HM_SEED"] = sys.argv[2]   # ranker + negative-sampling seed (SASRec seeds stay fixed)
    here = os.path.dirname(os.path.abspath(__file__))
    sys.argv = [os.path.join(here, "hm_train.py")]
    runpy.run_path(sys.argv[0], run_name="__main__")
