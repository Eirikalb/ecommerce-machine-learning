# Gallery: what the image model picks, and how it turned out

Window: the **2,615 articles first sold in Oct–Nov 2019** (pre-COVID), in 57 departments with at least 30 launches.
The model is trained only on launches whose outcome was known before 1 October 2019. For each department it ranks the
new articles by predicted units sold in weeks 2–8. A **winner** is an article in its department's true top 10% by
those units.

Model: the current image model (E10n in REPORT.md). Next to the attributes, sibling history and text it has a small
neural network that reads the product photo (OpenCLIP ViT-L-14) and the CLIP embedding of the name and description, and
scores how well the article should sell relative to its department. An earlier version of this page used the
simpler photo-only model (d53a95a); it is in the git history.

Two moments are shown:
- **Before launch (W=0).** The model sees the product attributes, the name and description, the price position and
  **the product photo**. It sees no sales.
- **After 2 days of sales (W=2).** The same, plus the article's first two days of purchases.

The departments shown are the four with the **most units sold** in the window, where a buyer's decision matters most.
They were chosen by size, not by how well the model did. Under each photo: predicted rank in the department, **WIN** if
it was a true winner, the product name, and "pred / actual" units in weeks 2–8 with the true rank in the department.

Reproduce: `predict_winners.py --start 2019-10-01 --w 0 2`, then `gallery_build.py` on the two CSVs (see REPORT.md,
"How to run it"). All rankings are in `predictions/winners_2019-10-01_2019-12-01_W{0,2}.csv`.

#### All departments in the window

| | Winners in predicted top 10% | Top-half share of predicted top 10% | Units vs perfect pick |
|---|---|---|---|
| W=0 model | 21% (random 10%) | 70% (random 50%) | 50% |
| W=2 model | 26% (random 10%) | 81% (random 50%) | 59% |

The earlier photo-only model scored 17% / 66% / 46% before launch and 28% / 82% / 60% after 2 days in this window.
The new model is clearly better before launch; after 2 days it is slightly worse here, and Oct–Nov 2019 is one of the
two windows (of 7) where the new model loses ground. The COVID window (Apr–May 2020, 3,606 launches): 25% / 28%
winners in the predicted top 10% at W=0 / W=2, and 57% / 63% of the units a perfect pick would catch (earlier model:
21% / 28%, 48% / 62%).

**How to read this.** Exact top-10% hits are hard: about 25 winners per department, and two articles a few units apart
can sit on either side of the line. The better test for a buyer is whether the shortlist is *good*. 70% of what
the model flags before launch sells in the top half of its department, and after two days of sales it's over 80%.

### Knitwear (95 launches, 9 winners, 81,284 units in weeks 2-8)

**Before launch (W=0): 1 of the top 8 are true winners (random: 0.8); 6 of 8 sold in the top half.**

| ![0825688002](gallery/0825688002.jpg) | ![0693246011](gallery/0693246011.jpg) | ![0826500002](gallery/0826500002.jpg) | ![0693246008](gallery/0693246008.jpg) | ![0825688001](gallery/0825688001.jpg) | ![0826492006](gallery/0826492006.jpg) | ![0828114001](gallery/0828114001.jpg) | ![0794793003](gallery/0794793003.jpg) |
|---|---|---|---|---|---|---|---|
| #1 **WIN** | #2  | #3  | #4  | #5  | #6  | #7  | #8  |
| Dinara | Chip | Josef | Chip | Dinara | Dame | Esmeralda | Tambov |
| pred 886 / actual 1952 (#4) | pred 860 / actual 797 (#46) | pred 857 / actual 868 (#42) | pred 847 / actual 169 (#89) | pred 837 / actual 1549 (#17) | pred 834 / actual 426 (#66) | pred 821 / actual 1568 (#14) | pred 815 / actual 1493 (#20) |

**After 2 days of sales (W=2): 0 of the top 8 are true winners (random: 0.8); 7 of 8 sold in the top half.**

| ![0828114001](gallery/0828114001.jpg) | ![0831211001](gallery/0831211001.jpg) | ![0812167004](gallery/0812167004.jpg) | ![0828114002](gallery/0828114002.jpg) | ![0825688001](gallery/0825688001.jpg) | ![0831211002](gallery/0831211002.jpg) | ![0826500001](gallery/0826500001.jpg) | ![0788632004](gallery/0788632004.jpg) |
|---|---|---|---|---|---|---|---|
| #1  | #2  | #3  | #4  | #5  | #6  | #7  | #8  |
| Esmeralda | Romana | Macy | Esmeralda | Dinara | Romana | Josef | Douglas |
| pred 1170 / actual 1568 (#14), day1-2 13 | pred 1000 / actual 1563 (#15), day1-2 18 | pred 992 / actual 1334 (#22), day1-2 13 | pred 966 / actual 872 (#41), day1-2 6 | pred 966 / actual 1549 (#17), day1-2 10 | pred 947 / actual 695 (#50), day1-2 14 | pred 940 / actual 1021 (#34), day1-2 5 | pred 936 / actual 889 (#39), day1-2 5 |

### Dress (88 launches, 8 winners, 40,445 units in weeks 2-8)

**Before launch (W=0): 0 of the top 8 are true winners (random: 0.7); 5 of 8 sold in the top half.**

| ![0754262006](gallery/0754262006.jpg) | ![0824821002](gallery/0824821002.jpg) | ![0754262001](gallery/0754262001.jpg) | ![0754262005](gallery/0754262005.jpg) | ![0824821003](gallery/0824821003.jpg) | ![0810594001](gallery/0810594001.jpg) | ![0835247002](gallery/0835247002.jpg) | ![0830770002](gallery/0830770002.jpg) |
|---|---|---|---|---|---|---|---|
| #1  | #2  | #3  | #4  | #5  | #6  | #7  | #8  |
| Paris tunic | PC Waterfall | Paris tunic | Paris tunic | PC Waterfall | My Boo Dress | Supernova | Milk |
| pred 1050 / actual 376 (#47) | pred 944 / actual 151 (#68) | pred 677 / actual 666 (#18) | pred 638 / actual 865 (#12) | pred 632 / actual 583 (#27) | pred 564 / actual 221 (#60) | pred 547 / actual 502 (#36) | pred 509 / actual 986 (#10) |

**After 2 days of sales (W=2): 1 of the top 8 are true winners (random: 0.7); 5 of 8 sold in the top half.**

| ![0754262006](gallery/0754262006.jpg) | ![0754262005](gallery/0754262005.jpg) | ![0754262001](gallery/0754262001.jpg) | ![0787696006](gallery/0787696006.jpg) | ![0824821002](gallery/0824821002.jpg) | ![0830770002](gallery/0830770002.jpg) | ![0824821003](gallery/0824821003.jpg) | ![0806261001](gallery/0806261001.jpg) |
|---|---|---|---|---|---|---|---|
| #1  | #2  | #3  | #4  | #5  | #6  | #7  | #8 **WIN** |
| Paris tunic | Paris tunic | Paris tunic | Freedom | PC Waterfall | Milk | PC Waterfall | Magnolia |
| pred 1279 / actual 376 (#47), day1-2 7 | pred 1276 / actual 865 (#12), day1-2 5 | pred 1098 / actual 666 (#18), day1-2 6 | pred 1012 / actual 111 (#71), day1-2 32 | pred 987 / actual 151 (#68), day1-2 3 | pred 958 / actual 986 (#10), day1-2 30 | pred 851 / actual 583 (#27), day1-2 8 | pred 845 / actual 1134 (#4), day1-2 18 |

### Expressive Lingerie (64 launches, 6 winners, 29,760 units in weeks 2-8)

**Before launch (W=0): 2 of the top 8 are true winners (random: 0.8); 5 of 8 sold in the top half.**

| ![0737224001](gallery/0737224001.jpg) | ![0807174001](gallery/0807174001.jpg) | ![0737224002](gallery/0737224002.jpg) | ![0737224003](gallery/0737224003.jpg) | ![0824148001](gallery/0824148001.jpg) | ![0807174003](gallery/0807174003.jpg) | ![0775077001](gallery/0775077001.jpg) | ![0737543002](gallery/0737543002.jpg) |
|---|---|---|---|---|---|---|---|
| #1 **WIN** | #2  | #3 **WIN** | #4  | #5  | #6  | #7  | #8  |
| Holly Thong Mynta 2p | Lupin padded softbra | Holly Thong Mynta 2p | Holly Thong Mynta 2p | Chrissie Padded Soft B | Lupin padded softbra P | Piper padded abeline s | Lumiere padded abeline |
| pred 567 / actual 1574 (#4) | pred 562 / actual 127 (#53) | pred 506 / actual 2008 (#2) | pred 436 / actual 792 (#12) | pred 424 / actual 466 (#22) | pred 397 / actual 99 (#55) | pred 394 / actual 485 (#20) | pred 363 / actual 225 (#36) |

**After 2 days of sales (W=2): 3 of the top 8 are true winners (random: 0.8); 6 of 8 sold in the top half.**

| ![0737224001](gallery/0737224001.jpg) | ![0824148001](gallery/0824148001.jpg) | ![0737224002](gallery/0737224002.jpg) | ![0797524001](gallery/0797524001.jpg) | ![0764598002](gallery/0764598002.jpg) | ![0763673002](gallery/0763673002.jpg) | ![0812428001](gallery/0812428001.jpg) | ![0839158001](gallery/0839158001.jpg) |
|---|---|---|---|---|---|---|---|
| #1 **WIN** | #2  | #3 **WIN** | #4  | #5  | #6 **WIN** | #7  | #8  |
| Holly Thong Mynta 2p | Chrissie Padded Soft B | Holly Thong Mynta 2p | Norman padded softbra | Clemenza soft bra | Holly Push Bralette w. | Charlotte Push Body AO | Peach bandeau |
| pred 698 / actual 1574 (#4), day1-2 4 | pred 632 / actual 466 (#22), day1-2 4 | pred 544 / actual 2008 (#2), day1-2 3 | pred 526 / actual 182 (#44), day1-2 6 | pred 428 / actual 326 (#31), day1-2 13 | pred 424 / actual 2074 (#1), day1-2 6 | pred 422 / actual 204 (#40), day1-2 5 | pred 416 / actual 831 (#11), day1-2 11 |

### Jersey fancy (68 launches, 6 winners, 22,984 units in weeks 2-8)

**Before launch (W=0): 3 of the top 8 are true winners (random: 0.7); 4 of 8 sold in the top half.**

| ![0733101002](gallery/0733101002.jpg) | ![0857880001](gallery/0857880001.jpg) | ![0733101004](gallery/0733101004.jpg) | ![0820868001](gallery/0820868001.jpg) | ![0828933003](gallery/0828933003.jpg) | ![0794494003](gallery/0794494003.jpg) | ![0820868003](gallery/0820868003.jpg) | ![0837443002](gallery/0837443002.jpg) |
|---|---|---|---|---|---|---|---|
| #1 **WIN** | #2 **WIN** | #3 **WIN** | #4  | #5  | #6  | #7  | #8  |
| Patricia | Mira body | Patricia | Jalin Party | Mignon body | Minnie body | Jalin Party | Chip body |
| pred 1055 / actual 1570 (#2) | pred 944 / actual 1710 (#1) | pred 928 / actual 1043 (#3) | pred 788 / actual 138 (#49) | pred 759 / actual 105 (#53) | pred 630 / actual 514 (#15) | pred 544 / actual 43 (#63) | pred 487 / actual 65 (#61) |

**After 2 days of sales (W=2): 3 of the top 8 are true winners (random: 0.7); 6 of 8 sold in the top half.**

| ![0857880001](gallery/0857880001.jpg) | ![0733101002](gallery/0733101002.jpg) | ![0820868001](gallery/0820868001.jpg) | ![0733101004](gallery/0733101004.jpg) | ![0820671002](gallery/0820671002.jpg) | ![0828933003](gallery/0828933003.jpg) | ![0794494003](gallery/0794494003.jpg) | ![0799428003](gallery/0799428003.jpg) |
|---|---|---|---|---|---|---|---|
| #1 **WIN** | #2 **WIN** | #3  | #4 **WIN** | #5  | #6  | #7  | #8  |
| Mira body | Patricia | Jalin Party | Patricia | Carmen top | Mignon body | Minnie body | Tyrion sweater |
| pred 1847 / actual 1710 (#1), day1-2 37 | pred 1413 / actual 1570 (#2), day1-2 13 | pred 1153 / actual 138 (#49), day1-2 12 | pred 1047 / actual 1043 (#3), day1-2 4 | pred 996 / actual 648 (#11), day1-2 14 | pred 978 / actual 105 (#53), day1-2 8 | pred 823 / actual 514 (#15), day1-2 4 | pred 800 / actual 397 (#20), day1-2 11 |

## What the model "sees"

These notes come from looking at the photos above. They describe what the model's picks have in common, not the
model's internals.

- **It favours the familiar, wearable version of the season's look.** Before launch, the top of knitwear is led by
  neutral high-necked jumpers (sage, camel, cream, beige), the top of fancy jersey is a glitter mock-neck top (Patricia)
  and a plain black mock-neck body (Mira), and lingerie is led by a black lace thong two-pack (Holly). That matches a
  measured pattern: across 51,000 past launches, the photos most similar to the department's launches of the past year
  were about twice as likely to become winners as the most novel ones (12% vs 6.6%), in every season.
- **That fixed one known miss.** The earlier photo-only model put the sleeveless glitter tank (Jalin Party, true #49 of
  68) first in fancy jersey. The new model, which also reads the name and description, puts the department's true top
  three first, before a single sale, and the tank fourth.
- **It can't tell the winners within a wearable family.** In knitwear the top jumpers look much alike to it;
  one is a winner (Dinara in sage, true #4) and a similar roll-neck sold in the bottom tenth (Chip in camel, #89). Six
  of the eight still sold in the top half, which is what a buyer needs from a shortlist.
- **Statement pieces are still its blind spot.** A zebra-print body, a frilled black lace bralette (Lupin, ranked #2,
  true #53) and the glitter tank were all ranked high and sold in the bottom third.
- **Dresses remain the hard case.** No top-8 dress before launch was a winner. After 2 days, one enters: Magnolia, a
  smocked patchwork snake-print dress with 18 sales in two days (true #4). The model ranks whole style lines together
  (three Paris tunics, two PC Waterfall dresses), and a line that misses takes several places with it.

For a buyer: before launch, use the ranking as a **shortlist of what fits the season and the customer**, and expect it
to lean towards safe, familiar looks. Let the first days of sales decide among similar items and rescue the bold piece
that turns out to sell.
