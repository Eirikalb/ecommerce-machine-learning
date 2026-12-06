# Overnight push, 7 December 2026: two autoresearch loops on the H&M recommender

Two loops run in parallel tonight, each in its own git worktree and branch, from 00:30 until 07:30.

- **R (ranker):** the ranker is still limited by its features. 70% of the purchases the candidate stage finds are
  ranked below position 12. Find out why, and fix it.
- **P (pooling):** 78% of a week's purchases are never among the candidates. Find out how much of that is
  reachable, mainly by pooling signals across similar customers ("taste twins") and other collaborative signals.

The person who owns this work wants results that move the number, or a clear, evidenced account of where the limit
is. Be ambitious. Try the bold idea as well as the safe one, but measure everything with the harness.

## Read first

1. `autoresearch/HANDOFF.md`, sections 2 to 5: where things live, the rules, and how loops run.
2. `autoresearch/hm/program.md`: the harness contract (the "Harness v2" section at the end is current).
3. `autoresearch/hm/agenda.md`: every bet so far (B1 to B25), with what worked and what did not. Do not repeat a
   rejected idea without a new reason.
4. `autoresearch/report/hm_autoresearch.pdf` (or the `.tex`): the write-up of the system and the findings so far.
5. This file.

## Where we stand

- The code on `main` is B24a plus the B25c memory rewrite: two LambdaRank rankers on disjoint negative samples, four
  SASRec seeds, about 215 candidates per customer from eight sources, 43 features.
- B24a scored a three-week mean of **0.040944** (weeks 0.040848, 0.039874, 0.042109) on its own SASRec chain. A run on
  a different but valid chain gave 0.040625, so chain-to-chain variation is about 0.0003, the merge bar.
- B23c (one ranker, four seeds) scored 0.040847 and was submitted to Kaggle: private 0.03536, about 6th of 2,954.
- Candidate recall is about 22%. Of the found purchases, 30% reach the top 12, 42% the top 24, 81% the top 100.

**Ceiling analysis so far** (`ceiling_oracles.py`, output in `ceiling_oracles_0819.txt` and `ceiling_oracles_0812.txt`).
Each row is an upper bound computed with knowledge of the test week itself, on the week of 19 August:

| If you knew ... | MAP@12 |
|---|---|
| this week's own 12 best sellers (one list for all) | 0.011 |
| what your 1,000 nearest taste twins buy this week (style-profile twins) | 0.015 |
| the exact product types you buy this week, then the week's best sellers of those types | 0.079 |
| the exact product type and colour | 0.27 |
| the exact style (product_code) | 0.69 |
| the real system, no oracle | about 0.034 to 0.036 |

- In one week, 72,000 buyers bought 20,000 different products. The week's top 1,000 products cover 44% of purchases,
  and its top 10,000 cover 93%.
- 69% of purchases are of a product type the customer bought before, but only 10% of a style bought before, and 4% of
  the exact product.
- So taste at the level of type is largely known. The uncertainty is which specific product among near-substitutes.
  Coarse personas are a weak signal: even a perfect persona oracle scores less than half of the real system.
- Open: is a better twin space (the specific products bought, or the SASRec customer vectors) much stronger than
  style profiles? `ceiling_twins.py` tests this as a real candidate source.

**Analysis data for the week of 19 August** is in `~/.cache/hm/ceiling/`, written by `ceiling_dump.py` (running
until about 01:10; wait for it with `wait_quiet.py ceiling_dump 540`, repeated until it says quiet):
- `cands_0819.parquet`: every candidate with the ranker's score and each source's rank, plus `seq_score`, `seq_rel`;
- `truth_0819.parquet`: the week's purchases with the SASRec score and rank among all products sold in the 28 and 90
  days before;
- `preds_0819.parquet`: the system's 12 per customer;
- `hvec_0819.npy` and `hcid_0819.npy`: the SASRec customer vectors of the week's buyers.

These hold customer ids: keep them in the cache, and never commit or print customer ids.

Ready-made analysis scripts in `autoresearch/hm/`: `ceiling_system.py` (where the misses are, sliced),
`ceiling_twins.py` (taste twins as a real source), `ceiling_examples.py` (anonymised example customers; write its
output outside the repository). `analyze.py` is the older error analysis.

## Shared rules for tonight

**The harness is fixed.** `hm_prepare.py`, the three val weeks (2, 9 and 16 Sep 2020), the scorer, and the check week
(26 Aug), which nobody uses tonight. A bet merges into your branch only if its full three-week mean beats your
branch's best by at least +0.0003 with no week falling sharply. Run screens (`screen.py`) only to filter ideas.

**Analysis and oracle probes** may use the week of 19 August 2020 or earlier, never the val or check weeks.
Information from the future (oracle or leak features) is allowed only in analysis scripts, to measure what
information is missing. It must never be kept in `hm_train.py`.

**One machine, two loops** (16 GB, Apple M2 Pro):
- Run every heavy job through the lock, in the background:
  `$PY autoresearch/hm/locked.py <log> <script.py> [args]`. Then wait with `wait_run.py <log>`. Heavy means full
  runs of `hm_train.py`, `seq_warm.py`, `ceiling_dump.py`, and any job over about 3 GB or 10 minutes. Only one
  heavy job runs at a time on the machine. The other loop may be holding the lock, so plan analysis work for the wait.
- Light work can run outside the lock: screens, analysis scripts on the saved files, reading, writing code. Keep each
  job under about 3 GB.
- `train_parts` is now one folder per checkout (`hm_train.PART_DIR`), so the two loops' full runs cannot clobber
  each other. SASRec snapshots in `~/.cache/hm/seq_snapshots` are shared and keyed by config, so they are safe to share.
- Never edit, check out, reset or delete anything in the other loop's worktree or branch. Read it freely.
- Write a short status to `~/.cache/hm/overnight/<R or P>_status.md` after each result: your best confirmed score,
  what is running, and what comes next. Read the other loop's status file before starting a heavy job.

**Baseline.** Loop R runs the unchanged code once in full first, under the lock, and writes the three week scores to
`~/.cache/hm/overnight/baseline.txt`. Both loops use that run as the reference for tonight. Loop P starts with analysis
while it runs.

**Working rules** (unchanged from the earlier loops):
- One simple command per Bash call, and Edit/Write for file changes.
- Log every run with `autoresearch/tools/append_row.py autoresearch/hm/results_v2.tsv <fields>`. Use bet ids R1, R2
  ... or P1, P2 ..., with mode `full`, `screen` or `analysis`.
- `timeout` of 590 s or less on any foreground command. Run long jobs in the background and wait on them.
- Never discard working-tree changes with `git checkout`, `git restore` or `git reset --hard`. Use
  `git show <rev>:<path>` plus Write, or commit plus revert. No `rm -rf`, and never kill a process you did not start.
- Use only free resources: local models and CPU/MPS. No paid APIs.
- Never ask the user anything, and never end your turn. When a bet is done, start the next. Keep going until 07:30.
- Commit on your branch as you go. Do not push, and do not merge to `main`.
- Outputs are aggregates only, with no customer ids. No product photos in anything you write.

## Reporting

- Keep your track's bets in `autoresearch/hm/agenda.md` as before, with the result and the reasoning for each.
- By 07:30, write `autoresearch/hm/REPORT_<R or P>.md` and commit it. It should contain:
  - the headline: the best confirmed three-week mean against tonight's baseline;
  - the most important things learned, with numbers;
  - the failure taxonomy or ceiling numbers your analysis produced;
  - every bet in one table: idea, result, kept or not, why;
  - what you would do next.
  Write it in plain, complete sentences: no catchy headings, no eyebrow labels.
