# Product images loop (v3), on main

This folder is a copy of `autoresearch/early/` from branch `claude/images-v3-f88f7c`, commit 95070a8, taken on
30 Nov 2026.

The images loop worked on the same task as the early-winner loop: it adds CLIP photo and text features to the
early-winner model. It also ran in the same folder name on its own branch. The two loops changed the same model and
docs in different ways, so this copy sits next to `autoresearch/early/` instead of being merged into it.

**Path note:** the code and docs here still refer to `autoresearch/early/...`, because that is where they ran. To
re-run anything, check out the branch, or run from this folder and read `early` as `images` in the paths.

**Not included:**
- the 71 product photos in `gallery/`;
- the 4 contact sheets in `sheets/`.

They are H&M's photos from the Kaggle dataset, and this repo is public, so `GALLERY.md` and `REPORT.md` link to files
that aren't here. The photos are still on the local branch, and `~/.cache/hm/images/` holds the full image set.

**Start with:**
1. `HANDOFF.md`;
2. `REPORT.md`;
3. `MODEL_CARD.md`;
4. `HOLDOUT.md`;
5. `SHIP.md`.

The results logs are `results_img.tsv` and `results_holdout.tsv`. For the whole project, see `../HANDOFF.md`.
