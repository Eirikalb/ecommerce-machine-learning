import subprocess, csv, io, re, sys
K = "/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/kaggle"
rows, token = [], None
for page in range(60):
    cmd = [K, "competitions", "leaderboard", "h-and-m-personalized-fashion-recommendations", "-s", "-v", "--page-size", "200"]
    if token:
        cmd += ["--page-token", token]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=90).stdout
    m = re.search(r"Next Page Token = (\S+)", out)
    body = "\n".join(l for l in out.splitlines() if not l.startswith("Next Page Token"))
    got = list(csv.DictReader(io.StringIO(body)))
    rows += got
    if not m or not got:
        break
    token = m.group(1)
with open("hm_leaderboard.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows), "teams; top", rows[0]["score"], "last", rows[-1]["score"])
