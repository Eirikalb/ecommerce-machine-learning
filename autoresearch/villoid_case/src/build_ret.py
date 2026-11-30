"""Rebuild retention.html from src/ret_body.html + src/ret_js.js.

The page borrows the CSS and the chart helpers from recs.html, so all three case pages look the same.
Figure data: src/ret_data.json (aggregates from the churn loop's case_data.json) and the uplift simulation
(c102), read from branch claude/churn-v3-fbd311 with `git show`.

Usage:  python autoresearch/villoid_case/src/build_ret.py [output.html]   (default: ../retention.html)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.dirname(HERE)

recs = open(os.path.join(CASE, "recs.html")).read()
head = recs[:recs.index("</style>") + len("</style>")].replace(
    "<title>H&amp;M recommender case</title>", "<title>Villoid retention case</title>")
helpers = recs[recs.index("<script>"):recs.index("  /* §1 MAP@12 explainer */")].rstrip()

data = json.load(open(os.path.join(HERE, "ret_data.json")))
case = json.loads(subprocess.check_output(
    ["git", "-C", CASE, "show", "claude/churn-v3-fbd311:autoresearch/churn/case_data.json"]))
uplift = {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in case["c102"].items()}

js = (open(os.path.join(HERE, "ret_js.js")).read()
      .replace("__DATA__", json.dumps(data, ensure_ascii=False))
      .replace("__UPLIFT__", json.dumps(uplift, ensure_ascii=False)))
body = open(os.path.join(HERE, "ret_body.html")).read()

out = head + "\n" + body.rstrip() + "\n\n" + helpers + "\n\n" + js + "\n})();\n</script>\n"
dest = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CASE, "retention.html")
open(dest, "w").write(out)
print(f"wrote {dest} ({len(out):,} bytes)")
