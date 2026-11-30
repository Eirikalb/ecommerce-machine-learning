# Villoid case pages: where everything is

*For the whole project (the loops, data, environment, orchestration and next steps), start with
[`../HANDOFF.md`](../HANDOFF.md).*

Three research-paper-style case pages for Villoid (a Norwegian multi-brand online fashion retailer), built from the
v3 autoresearch loops on H&M's public Kaggle data. All three pages are self-contained HTML, published as private
claude.ai artifacts. The repo copy here is the source of truth; republish a page by publishing the same file path
(from a new thread, pass the artifact URL as `url`).

## The artifacts

| Page | File | Artifact | Headline |
|---|---|---|---|
| Case 1 · Buying (early winners) | `index.html` | https://claude.ai/artifact/Edd6x5SxsHowFMsT1YLqvc | Real weekly sales, five Villoid-sized samples: +2.2 to +2.8 points of gross margin within departments, +4.6 to +5.2 with department budgets. **2.6–8.1 MNOK a year** on 2025 accounts (cautious model, calibrated cost 0.365, 32.4% of sales in scope). |
| Case 2 · Retention | `retention.html` | https://claude.ai/artifact/T7wDhfvoeYrPxkhzWUwCeX | Full-year replay, 4-weekly value list + day-14 second-purchase email, email consent proxy (38%), 35% returns: **about 4–6 MNOK a year at a 10% win-back**. |
| Case 3 · Recommender (technical) | `recs.html` | https://claude.ai/artifact/3WFmt71ZpDbAbSqwBaDXBY | MAP@12 from 0.007 to 0.040 on three weeks; **0.03536 on Kaggle's hidden test week (private), about 6th of 2,954**. |
| Autoresearch Lab dashboard | `../dashboard/index.html` | https://claude.ai/artifact/L8mfxN9CqCQFkam1Nd22fW | Data file of a Dashboard-type artifact. Rows come from the loops' results TSVs via `../dashboard/sync.py plan` then an ArtifactData batch, then `sync.py commit`. |
| First text version (superseded) | lives in Claude Docs | https://claude.ai/artifact/WKAZVLhHFJkZCAU4qvtwcK | "Villoid business case: AI for buying and retention". Older numbers (15 MNOK, even weekly demand); kept only for history. |

All Villoid money uses its 2025 income statement as given by the author: revenue 518.1 MNOK, cost of goods 273.7
MNOK, gross margin 244.4 MNOK (47.2%), EBIT 47.6 MNOK. Nothing else about Villoid is assumed.

## How each page is built

- `index.html` and `recs.html`: edit directly. CSS at the top, body, then one `<script>` with the chart helpers
  (`el`, `txt`, `lin`, `tipFor`, `yAxis`, `hoverZones`, `pairChart`, `groupLines`) and one block per figure.
- `retention.html`: generated. Edit `src/ret_body.html` (text and figure shells) and `src/ret_js.js` (charts), then
  run `python autoresearch/villoid_case/src/build_ret.py`. It borrows the CSS and chart helpers from `recs.html`, and
  the figure data from `src/ret_data.json` plus the uplift simulation on branch `claude/churn-v3-fbd311`.
- The pages use H&M figures for descriptive data and the Villoid-sized copy (online only, 2% of customers, five
  disjoint samples) for money. Figures and tables are numbered in order; renumber when inserting one.

## Where the numbers come from

| Case | Branch (each has a worktree under `.claude/worktrees/`) | Files to read first |
|---|---|---|
| Buying | `claude/early-v3-ca58e3` | `autoresearch/early/VILLOID_WORTH.md` (§2f = the planning table), `CASE_NUMBERS.md`, `BRIEF.md`, `SHADOW.md`, `V3_SUMMARY.md`, `program.md` (the six-part keep rule) |
| Retention | `claude/churn-v3-fbd311` | `autoresearch/churn/PAGE_FIGURES.md` (each page figure with its source row), `CASE_NUMBERS.md`, `RETENTION_MEMO.md`, `V3_SUMMARY.md`, `CASE_OUTLINE.md` |
| Recommender | `claude/hm-v3-558fb6` | `autoresearch/hm/agenda.md`, `results_v2.tsv` |
| Photos | `claude/images-v3-f88f7c` | `autoresearch/early/REPORT.md`, `MODEL_CARD.md`, `HANDOFF.md`, `HOLDOUT.md` |
| Kaggle run | `claude/hm-kaggle-submit` (worktree `~/.cache/hm/kaggle_sub`) | `kaggle/` here |

## The Kaggle test (`kaggle/`)

- The H&M loop's best kept model (B23c, 0.040847 on its three test weeks), run in the harness's `submit` mode on
  all 1,371,980 customers for the hidden week 23–29 Sep 2020. Predictions are made in chunks of 40,000 customers. A
  check (`HM_VERIFY_CHUNK=1`) confirmed chunking changes nothing: 20,000 of 20,000 lists were identical.
- `kaggle_submit.patch`: the changes on top of B23c:
  - chunked inference;
  - per-week memo of the SVD and ItemCF tables;
  - its own `kaggle_parts` cache, so the live loop's `train_parts` is untouched;
  - a 4 h time budget.
- `check_week_2020-08-26.log`: the untouched check week, MAP@12 **0.035969** (own purchases then best sellers
  0.0196).
- `submit_run.log`: the full run, 1.6 h, peak 4.4 GB.
- Kaggle late submission **59146965**: private **0.03536**, public **0.03510**.
- `hm_final_leaderboard.csv`: 2,954 teams, read through the API on 30 Nov 2026 (top 0.03792, median 0.02177).
  0.03536 ranks 6th; if that board is the public one, 0.03510 ranks 7th.
- To reproduce: `cd ~/.cache/hm/kaggle_sub/autoresearch/hm && HM_MODE=submit HM_INFER_CHUNK=40000
  <repo>/.venv/bin/python -u hm_train.py`. Then zip `submission.csv` and run
  `kaggle competitions submit -c h-and-m-personalized-fashion-recommendations -f submission.zip -m "..."`.
  The Kaggle CLI and its token are already set up in the repo's `.venv`.

## Scripts in `src/`

- `rec_baselines.py`, `rec_baselines_check.py`: naive MAP@12 baselines (random, best sellers, by age band, own purchases
  then best sellers) on the three test weeks and on the check week. They import the H&M harness from the
  `claude/hm-v3-558fb6` worktree path.
- `lb_pages.py`: pages through the Kaggle leaderboard API into a CSV.

## Open items, as of 30 Nov 2026

- **Recommender page.** The loop's newest best is 0.040944 (B24a, two rankers, not yet confirmed); the page quotes
  0.0401. A Kaggle resubmission with B24a would show whether +0.0001 holds.
- **Retention page.** It now includes C128–C146:
  - fresh dates and which steps generalise;
  - the pre-registered simplification;
  - reproduction;
  - timing;
  - per-customer actions;
  - consent value;
  - the realistic premium base;
  - budget scenarios (since the restructure into a paper, one sentence in §6.4; the scenario table was cut);
  - who ends up on the list.

  Not on it yet: the data-sources table (C148) and `DATA_SPEC.md` (C149), both in progress.
- **Buying page.** §9.1 now carries the returns and sold-out sensitivity (E138–E139; 1.4–7.2 MNOK at 25–35%
  returns), and the calculator has a returns control. Not on it yet:
  - buyer-plus-model policies: the model alone beats them on full H&M (E135);
  - switching the model off in weak segments costs a third of the gain (E136);
  - the data-sources table and the gain by season (E140–E141, running).
- The four loops are stopped. As of 30 Nov 2026 their work is merged into `main` and pushed; the images loop is in
  `autoresearch/images/`. See `../HANDOFF.md`.
