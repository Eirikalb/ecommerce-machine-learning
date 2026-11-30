# Handoff: the H&M autoresearch loops and the Villoid case pages

Read this first. It explains what exists, where it lives, how it runs, what is true so far, and what to do next,
so that someone new can pick the work up without the original conversation. Written 30 Nov 2026.

## 1. What this project is

The repo explores H&M's public Kaggle data (*H&M Personalized Fashion Recommendations*: 31.8M purchases, 1.37M
customers, 105k articles with photos, Sep 2018 – Sep 2020) as a stand-in for **Villoid**, a Norwegian multi-brand
online fashion retailer. The goal is three research-quality business cases for a Villoid Labs AI role.

| Case | Question | Page | Headline |
|---|---|---|---|
| 1 · Buying | Can a model spot each department's best sellers in the first days, and what is that worth in stock decisions? | `villoid_case/index.html` | +2.2 to +2.8 points of gross margin within departments, +4.6 to +5.2 with department budgets; **2.6–8.1 MNOK a year** before returns, **1.4–7.2** at 25–35% returns |
| 2 · Retention | Who will stop buying, whose leaving costs money, when does contact pay? | `villoid_case/retention.html` | Ranking by expected lost value reaches 21% of the value at risk with 5% of customers; **about 4–6 MNOK a year** at a 10% win-back, after consent and returns |
| 3 · Recommender (technical) | How far can a two-stage recommender go, step by step? | `villoid_case/recs.html` | MAP@12 0.007 → 0.040 on our weeks; **0.03536 on Kaggle's hidden week, about 6th of 2,954** |

The work was done by four **autoresearch loops**: Claude Code sessions that run unattended, Karpathy style, each with a
fixed harness, one metric, a results log and a keep rule. A human-side **orchestrator** session watched them, synced
a dashboard, and wrote the case pages. See `NOTES.md` (this folder) for how autoresearch works and `hm_program.md` for
the original H&M brief.

**Reading order:**
1. this file;
2. `villoid_case/README.md`;
3. the three case pages;
4. each loop's `V3_SUMMARY.md` or `BRIEF.md`, then its `agenda.md`.

## 2. Where everything lives

**`main`** (this checkout) holds:
- `hm_fashion_exploration.ipynb`, the original notebook;
- `autoresearch/NOTES.md` and `hm_program.md`;
- `tools/append_row.py`;
- `dashboard/`;
- `villoid_case/` (pages, sources, Kaggle files);
- this file.

**On 30 Nov 2026 the four v3 loops were merged into `main` and pushed to GitHub** (public repo
`Eirikalb/ecommerce-machine-learning`):
- The H&M, early-winner and churn branches are merged as they are, into `autoresearch/hm/`, `autoresearch/early/` and
  `autoresearch/churn/`.
- The images loop ran in `autoresearch/early/` too, and changed the same model differently. Its branch is merged
  without changing files (PR #5), and its folder is copied to `autoresearch/images/`, photos included; see the README
  there.
- The loops' results logs (`results*.tsv`, `check*.tsv`) are gitignored on the branches. They are force-added on
  `main`, so the full experiment history is in the repo.

The branches still exist, each checked out as a git worktree under `.claude/worktrees/` (gitignored, but real
worktrees of this repo). **To resume a loop, work on its branch, not on main.** Then merge again.

| Loop | Branch / worktree | Folder | Brief · log · agenda | Metric (higher is better) | Best so far |
|---|---|---|---|---|---|
| **H&M recommender** | `claude/hm-v3-558fb6` · `.claude/worktrees/hm-v3-558fb6` | `autoresearch/hm/` | `program.md` · `results_v2.tsv` · `agenda.md` | MAP@12, mean of weeks starting 2, 9, 16 Sep 2020 | 0.040944 (B24a, two rankers, awaiting a full confirm run); last merged 0.040666 (B21b); Kaggle-submitted B23c 0.040847 |
| **Early winners (buying)** | `claude/early-v3-ca58e3` · `.claude/worktrees/early-v3-ca58e3` | `autoresearch/early/` | `program.md` · `results_v2.tsv` · `agenda.md` | units captured by the department top 10%, mean of W = 1–3 days and 7 rolling launch windows (Jun 2019 – Jul 2020) | default model 0.6194 (four seeds); August 2020 holdout 0.658 (four seeds) vs counting 0.527 |
| **Churn and value (retention)** | `claude/churn-v3-fbd311` · `.claude/worktrees/churn-v3-fbd311` | `autoresearch/churn/` | `program.md` · `results.tsv`, `results_villoid.tsv`, `results_bets.tsv` · `agenda.md` | churn PR-AUC, mean of six dates (Oct 2019 – Jul 2020) | 0.830 full H&M, 0.852 Villoid size; +0.055 over RFM on four fresh dates |
| **Product images** | `claude/images-v3-f88f7c` · `.claude/worktrees/images-v3-f88f7c` | `autoresearch/early/` on the branch, `autoresearch/images/` on main (same task as early winners) | `program.md` · `results_img.tsv`, `results_holdout.tsv` · `agenda.md` | same as early winners | 0.6192 (a30e8be); photos worth +0.7 to +1.0 points of margin at Villoid size |
| Kaggle submission (one-off) | `claude/hm-kaggle-submit` · `~/.cache/hm/kaggle_sub` | `autoresearch/hm/` | `villoid_case/kaggle/` | Kaggle MAP@12 | private 0.03536, public 0.03510 |

The older nov26/27 loops are on these branches:
- `claude/early-nov26-a211d2`
- `claude/churn-nov27-f4a396` (bet/C6)
- `claude/hm-nov26-34a122` (bet/b5-ensemble)
- `claude/images-nov27-a4fde0`

They are superseded and their sessions are stopped. Reproduction worktrees under `~/.cache/hm/repro*` are throwaway.

**The documents worth reading per loop** (all in the loop's folder on its branch):
- **Early winners:**
  - `BRIEF.md` (management summary);
  - `REPORT.md`;
  - `CASE_NUMBERS.md` (every margin figure with its five-sample range and source run);
  - `VILLOID_WORTH.md` (§2f is the planning table, §2g the sensitivity to returns and sell-outs);
  - `SHADOW.md` (a month of shadow running before go-live);
  - `V3_SUMMARY.md`;
  - `MODEL_CARD.md`;
  - `program.md` (includes the six-part keep rule).
- **Churn:**
  - `V3_SUMMARY.md`;
  - `CASE_NUMBERS.md`;
  - `PAGE_FIGURES.md` (each retention-page figure with its source row);
  - `RETENTION_MEMO.md` (the first 90 days for Villoid);
  - `BUDGET_SCENARIOS.md`;
  - `DATA_SPEC.md` (in progress);
  - `MODEL_CARD.md`;
  - `REPRO_CASE.md`;
  - `CASE_OUTLINE.md`.
- **Images:** `REPORT.md`, `MODEL_CARD.md`, `HANDOFF.md`, `HOLDOUT.md`, `SHIP.md` (draft), `W0_RECIPE.md`.
- **H&M:** `agenda.md`, which holds the state at handover, the big wins in order, next ideas and the memory rule.

## 3. Data and environment

- **Machine:** Apple M2 Pro, 16 GB, shared by all loops. Python 3.12 in `<repo>/.venv` (no `uv`). Run everything
  with `/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python`.
- **Raw data:** the Kaggle CSVs live in `<repo>/data/`, which is gitignored.
  - `hm_prepare.py` (on the H&M branch) writes compact parquet files to `~/.cache/hm/`: `transactions.parquet`,
    `articles.parquet`, `customers.parquet`, `customer_ids.parquet`.
- **Caches under `~/.cache/hm/` (about 54 GB):**
  - CLIP photo and text embeddings (`clip_vitl14.parquet`, `clip_text_vitl14.parquet`, …);
  - product images (`images/`);
  - SASRec snapshots (`seq_snapshots/`, keyed by config and date; safe to share);
  - per-run training parts (`train_parts/`). **The H&M harness deletes this folder's parquet files at the start of every
    run. Never point a second job at it** (the Kaggle run used `kaggle_parts/`).
- **Villoid-sized replicas:**
  - `~/.cache/hm_villoid`: online purchases only, a 2% hash sample of customers, built by `make_villoid_replica.py`
    on the early branch;
  - `hm_villoid_s1..s4`: four more disjoint 2% samples, by `make_replicas.py` on the churn branch;
  - `hm_villoid05` / `10`: 5% and 10% versions;
  - `hm_villoid_premium` / `premium2`: re-weighted toward larger baskets and longer gaps;
  - `~/.cache/hm_sub02/05/20`: all-channel subsamples.
- **The two-process rule:** PyTorch and LightGBM each bring their own libomp, so they can't share a process. SASRec
  runs in a spawned worker (`hm_seq.py`). The worker re-imports the training module, so it inherits the harness
  watchdog.
- **Memory:** the H&M loop is held to a peak of 6 GB in total (parent + worker), one job at a time. The harness
  watchdog kills runs over 9.5 GB or 1.2 × the time budget (1,800 s).
- **Kaggle:** the CLI is in `.venv/bin/kaggle`, with its token at `~/.kaggle/access_token`. The competition is
  `h-and-m-personalized-fashion-recommendations`. Late submissions are scored on both leaderboards but not ranked.

## 4. How a loop works

Each loop's `program.md` is its contract. The common rules, which every message to a loop restates:
- one simple command per Bash call, and Edit/Write for file changes;
- log every run with `autoresearch/tools/append_row.py <tsv> <fields…>`, never with heredocs or redirects;
- `timeout` 590 or less on any command, and long runs in the background, waited on;
- **never discard working-tree changes** with `git checkout`, `git restore` or `git reset`: use `git show <rev>:<path>`
  plus Write, or commit plus revert;
- use only free resources: no paid APIs (local models and CPU/MPS only);
- never ask the user, and never end the turn: when a bet is done, start the next;
- aggregates only in outputs: no customer ids, and no product photos in pages (copyright).

**Keep rules, as tightened during the work:**
- **H&M:** a change must raise the 3-week mean by at least +0.00025–0.0003 with no week collapsing. Screening runs
  (`HM_SAMPLE=0.1`, last week only) come first, then a full confirm run.
- **Early winners:** `program.md` holds the six-part rule:
  1. two seeds;
  2. at least 5 of 7 windows up;
  3. a gain on the last two windows;
  4. bundled changes judged part by part;
  5. a weeks-2–5 scoring as a warning flag;
  6. a one-time check on launches no decision has used (at Villoid, a month in shadow mode).
- **Images:** design and confirmation windows (pick on windows 0–3, confirm once on 4–6) with a bar that rises with the
  number of variants tried.
- **Churn:** the same six-part rule, translated (C144). Simplifications are pre-registered before they run (C142).
- **The lesson behind these rules:** E117, a photo + text network, won the 7 windows (+0.0108 over four seeds) but
  lost the untouched August 2020 holdout at every seed (0.621 vs 0.658). It was switched off. Re-using the same windows
  for every keep decision rewards lucky winners.

## 5. How the loops were driven (orchestration)

The four loop sessions run in the Claude desktop app's Code tab, on Opus 5.5 at effort xhigh, in bypassPermissions
mode:

| Loop | Session id |
|---|---|
| H&M | `local_ee949356-3d91-4e7f-82ff-ad6829d5e8b1` |
| Early winners | `local_1237fb06-398e-49bb-95fb-3c40cdd817f5` |
| Churn | `local_7095aca2-542d-453b-9e1a-46b4b783bcc5` |
| Images | `local_92e21307-b942-49ee-8e00-d3411b2a97c0` |

The orchestrator session started them, and two recurring prompts ran every 15 minutes. Those cron jobs belonged to the
orchestrator session, so recreate them in a new thread with `/loop` or a scheduled task.

**Watchdog**, run every 15 minutes:
1. List the four sessions (`mcp__ccd_session_mgmt__list_sessions`).
2. Check each is running on Opus 5.5 at xhigh; fix with `set_session_model` / `set_session_effort`.
3. If a loop is idle, read its last message (`list_events`) and send it concrete follow-on work with the rules
   restated.
4. Never approve a permission prompt for a loop. If one appears, add an allow rule for a harmless command and tell the
   loop to use the simple form.
5. Keep the old nov26/27 sessions stopped.

**Dashboard sync**, run every 15 minutes:
1. `"$PY" -I autoresearch/dashboard/sync.py plan` prints a JSON list of writes.
2. Send that list as `ArtifactData` `batch` to https://claude.ai/artifact/L8mfxN9CqCQFkam1Nd22fW.
3. On success, run `sync.py commit`; on failure, don't, and retry next time.

A "network error" reply can still have written the rows. If the next batch says `version_mismatch` / already exists,
the rows are there: just run `commit`.

**Things that went wrong, and what to do:**
- **Loops end a turn while a background job still runs.** They are woken when it finishes, but may sit idle. Tell them
  to work in the foreground while jobs run.
- **Network outages (`API Error … ENOTFOUND`) kill a loop's turn.** Send a "resume where you stopped: check `git
  status`, `git log -3` and the last results rows first" message.
- **A sleeping laptop stalls long runs.** The Kaggle run hung for 9 hours and had to be restarted.
- **Machine contention.** Another heavy job makes full runs hit their time kill. Screen with `HM_SAMPLE=0.1` while the
  machine is busy.
- **Check loop reports before quoting them.** Several headline numbers changed once a loop checked its own assumptions:
  - weekly demand was spread evenly at first;
  - the money first applied to all of gross margin instead of the 32% in scope;
  - the unit cost wasn't calibrated to Villoid's 47.2% margin;
  - returns were ignored.

  Trust `CASE_NUMBERS.md` / `VILLOID_WORTH.md` / `PAGE_FIGURES.md` over chat summaries.

**A message to restart a loop** (adapt the bets):

> Watchdog: <one line on what they just did>. Keep going with these free bets: <ID>. <what, how, what to report>.
> <ID>. … Log every result with append_row.py, update agenda.md and <docs>, and commit as you go. Rules (unchanged):
> one simple command per Bash call; Edit/Write for file changes; append_row.py for logging; timeout 590 or less;
> never discard working-tree changes with git checkout/restore/reset (use git show + Write, or commit + revert);
> only free resources, no paid API; never ask the user; never end the turn — when one bet is done, start the next.

## 6. The case pages and dashboard

See `villoid_case/README.md` for:
- every artifact link;
- how each page is built;
- which branch file each number comes from;
- open items per page.

In short:
- **`index.html` and `recs.html`** are edited directly.
- **`retention.html`** is generated: edit `villoid_case/src/ret_body.html` / `ret_js.js`, then run
  `python autoresearch/villoid_case/src/build_ret.py`.
- **To republish:** use the Artifact tool's `publish` with the page's file path. In a new thread, read the artifact by
  URL first.
- **The dashboard** (`dashboard/index.html`) is the data file of a Dashboard-type artifact. Its rows are synced, not
  edited.

**Villoid's own figures:** only its 2025 income statement is used: revenue 518.1, cost of goods 273.7, gross margin
244.4 MNOK (47.2%), EBIT 47.6 MNOK. Everything else comes from H&M data or is stated as an assumption.

## 7. What is known (the short version)

- **Buying:**
  - Counting the first days' sales is a strong baseline. The model adds +0.11 of units captured at Villoid size, and
    the edge holds on an untouched month.
  - Money depends on supplier lead time, how departments are planned today, the share of sales in scope (32%), the
    cost calibration, and above all **the return rate**.
  - Early markdowns lose money.
  - The model alone beats buyer-plus-model policies (E135). Switching it off in weak segments costs a third of the
    gain (E136).
  - A month of shadow running reads +2.4 points with a standard error of about 1. It takes about 3 months for 90%
    confidence.
- **Retention:**
  - The model beats RFM by +0.06 PR-AUC, and the lead holds on fresh dates.
  - The money comes from ranking by value, which BG/NBD × spend does as well as the full model.
  - Vouchers pay only on the value list.
  - The win-back is unknown until a holdout measures it.
  - Consent (38%) and returns (35% assumed) set the real number. Each extra consented customer is worth about €2.2 a
    year.
  - The churn level is unstable in shocks (up to 11 points off), so budget a ±10-point range.
- **Recommender:**
  - The big steps: all purchase history, a sequence model (SASRec), week-ahead training, and decayed popularity.
  - These didn't help: more candidates, bigger models, ensembles beyond two rankers.
  - Kaggle hidden week: 0.03536.
- **Photos:**
  - Photos help most before launch (+0.043 units captured on the holdout).
  - New-brand photography breaks the photo features unless each brand's embeddings are mean-aligned to the house
    (E24).
  - A readable trait checklist recovers almost none of the value.

## 8. Next steps, in priority order

1. **Get Villoid's real numbers.** The cases are now limited by Villoid inputs, not by modelling:
   - return rate;
   - outlet recovery;
   - supplier lead times;
   - share of gross margin from new-season launches;
   - consent share;
   - how department budgets are set.

   Each slots straight into `VILLOID_WORTH.md` §2f–2g and the retention calculator.
2. **H&M:** run the B24a full confirm run on a quiet machine, then resubmit to Kaggle from
   `~/.cache/hm/kaggle_sub` with the new model to see if +0.0001 holds. The chunked inference patch is in
   `villoid_case/kaggle/kaggle_submit.patch`.
3. **Pages:** add the open items listed in `villoid_case/README.md`:
   - buying: E135, E136, and the data-sources and season tables (E140–E141);
   - retention: the data-sources table and data spec (C148–C149).
4. **Shadow-mode design for Villoid:** `SHADOW.md` (early) and `RETENTION_MEMO.md` (churn) are ready to turn into a
   pilot plan.
5. **Research ideas not yet tried:**
   - a reorder rule that counts returns coming back (buying);
   - an uplift model from 50/50 history once it exists (retention);
   - per-brand text alignment in production (images);
   - a weekly-retrained Kaggle-style recommender for new arrivals, seeded by the early-winner pre-launch forecast.
