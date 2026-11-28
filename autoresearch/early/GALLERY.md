# Gallery: what the image model picks, and how it turned out

Window: the **2,615 articles first sold in Oct–Nov 2019** (pre-COVID), in 57 departments with at least 30 launches.
The model is trained only on launches whose outcome was known before 1 October 2019. For each department it ranks the
new articles by predicted units sold in weeks 2–8. A **winner** is an article in its department's true top 10% by
those units.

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

| | Winners in predicted top 10% | Share of the predicted top 10% that sold in the top half | Units vs perfect pick |
|---|---|---|---|
| Before launch (W=0) | 17% (random 10%) | 66% (random 50%) | 46% |
| After 2 days (W=2) | 28% (random 10%) | 82% (random 50%) | 60% |

The COVID window (Apr–May 2020, 3,606 launches) looks the same: 21% / 28% winners in the predicted top 10% at
W=0 / W=2, and 48% / 62% of the units a perfect pick would catch.

**How to read this.** Exact top-10% hits are hard: about 25 winners per department, and two articles a few units apart
can sit on either side of the line. The better test for a buyer is whether the shortlist is *good*. Two-thirds of what
the model flags before launch sells in the top half of its department, and after two days of sales it's over 80%.

### Knitwear (95 launches, 9 winners, 81,284 units in weeks 2-8)

**Before launch (W=0): 2 of the top 8 are true winners (random: 0.8); 5 of 8 sold in the top half.**

| ![0794793003](gallery/0794793003.jpg) | ![0812807002](gallery/0812807002.jpg) | ![0777070004](gallery/0777070004.jpg) | ![0779349001](gallery/0779349001.jpg) | ![0834188001](gallery/0834188001.jpg) | ![0763280008](gallery/0763280008.jpg) | ![0821031002](gallery/0821031002.jpg) | ![0812807001](gallery/0812807001.jpg) |
|---|---|---|---|---|---|---|---|
| #1  | #2  | #3 **WIN** | #4  | #5  | #6 **WIN** | #7  | #8  |
| Tambov | Pam | Cinderella | James | Kasia skirt | Peg | Jiminy | Pam |
| pred 1001 / actual 1493 (#20) | pred 849 / actual 1076 (#31) | pred 747 / actual 1653 (#9) | pred 722 / actual 685 (#51) | pred 695 / actual 354 (#75) | pred 629 / actual 1895 (#5) | pred 625 / actual 1590 (#12) | pred 617 / actual 187 (#88) |

**After 2 days of sales (W=2): 3 of the top 8 are true winners (random: 0.8); 7 of 8 sold in the top half.**

| ![0828114001](gallery/0828114001.jpg) | ![0831211001](gallery/0831211001.jpg) | ![0763270005](gallery/0763270005.jpg) | ![0812807002](gallery/0812807002.jpg) | ![0831211002](gallery/0831211002.jpg) | ![0738943012](gallery/0738943012.jpg) | ![0763280008](gallery/0763280008.jpg) | ![0812167004](gallery/0812167004.jpg) |
|---|---|---|---|---|---|---|---|
| #1  | #2  | #3 **WIN** | #4  | #5  | #6 **WIN** | #7 **WIN** | #8  |
| Esmeralda | Romana | Janet | Pam | Romana | Cinderella fold | Peg | Macy |
| pred 1043 / actual 1568 (#14), day1-2 13 | pred 1032 / actual 1563 (#15), day1-2 18 | pred 992 / actual 1828 (#7), day1-2 49 | pred 939 / actual 1076 (#31), day1-2 7 | pred 920 / actual 695 (#50), day1-2 14 | pred 911 / actual 2205 (#2), day1-2 72 | pred 886 / actual 1895 (#5), day1-2 13 | pred 855 / actual 1334 (#22), day1-2 13 |

### Dress (88 launches, 8 winners, 40,445 units in weeks 2-8)

**Before launch (W=0): 0 of the top 8 are true winners (random: 0.7); 4 of 8 sold in the top half.**

| ![0754262006](gallery/0754262006.jpg) | ![0754262001](gallery/0754262001.jpg) | ![0810594001](gallery/0810594001.jpg) | ![0754262005](gallery/0754262005.jpg) | ![0824821002](gallery/0824821002.jpg) | ![0830770002](gallery/0830770002.jpg) | ![0824821003](gallery/0824821003.jpg) | ![0839671001](gallery/0839671001.jpg) |
|---|---|---|---|---|---|---|---|
| #1  | #2  | #3  | #4  | #5  | #6  | #7  | #8  |
| Paris tunic | Paris tunic | My Boo Dress | Paris tunic | PC Waterfall | Milk | PC Waterfall | PC Dancer |
| pred 1003 / actual 376 (#47) | pred 952 / actual 666 (#18) | pred 937 / actual 221 (#60) | pred 825 / actual 865 (#12) | pred 786 / actual 151 (#68) | pred 762 / actual 986 (#10) | pred 690 / actual 583 (#27) | pred 654 / actual 250 (#58) |

**After 2 days of sales (W=2): 0 of the top 8 are true winners (random: 0.7); 5 of 8 sold in the top half.**

| ![0830770002](gallery/0830770002.jpg) | ![0754262001](gallery/0754262001.jpg) | ![0754262005](gallery/0754262005.jpg) | ![0787696006](gallery/0787696006.jpg) | ![0754262006](gallery/0754262006.jpg) | ![0824821001](gallery/0824821001.jpg) | ![0828991002](gallery/0828991002.jpg) | ![0824821003](gallery/0824821003.jpg) |
|---|---|---|---|---|---|---|---|
| #1  | #2  | #3  | #4  | #5  | #6  | #7  | #8  |
| Milk | Paris tunic | Paris tunic | Freedom | Paris tunic | PC Waterfall | Barbie | PC Waterfall |
| pred 1346 / actual 986 (#10), day1-2 30 | pred 1308 / actual 666 (#18), day1-2 6 | pred 1254 / actual 865 (#12), day1-2 5 | pred 1148 / actual 111 (#71), day1-2 32 | pred 1103 / actual 376 (#47), day1-2 7 | pred 1026 / actual 251 (#57), day1-2 1 | pred 941 / actual 448 (#41), day1-2 13 | pred 890 / actual 583 (#27), day1-2 8 |

### Expressive Lingerie (64 launches, 6 winners, 29,760 units in weeks 2-8)

**Before launch (W=0): 3 of the top 8 are true winners (random: 0.8); 6 of 8 sold in the top half.**

| ![0737224001](gallery/0737224001.jpg) | ![0807174001](gallery/0807174001.jpg) | ![0737543002](gallery/0737543002.jpg) | ![0737224003](gallery/0737224003.jpg) | ![0737224002](gallery/0737224002.jpg) | ![0824148001](gallery/0824148001.jpg) | ![0761296004](gallery/0761296004.jpg) | ![0764598002](gallery/0764598002.jpg) |
|---|---|---|---|---|---|---|---|
| #1 **WIN** | #2  | #3  | #4  | #5 **WIN** | #6  | #7 **WIN** | #8  |
| Holly Thong Mynta 2p | Lupin padded softbra | Lumiere padded abeline | Holly Thong Mynta 2p | Holly Thong Mynta 2p | Chrissie Padded Soft B | Fissa set bra + bottom | Clemenza soft bra |
| pred 496 / actual 1574 (#4) | pred 411 / actual 127 (#53) | pred 402 / actual 225 (#36) | pred 370 / actual 792 (#12) | pred 367 / actual 2008 (#2) | pred 354 / actual 466 (#22) | pred 343 / actual 1346 (#6) | pred 323 / actual 326 (#31) |

**After 2 days of sales (W=2): 4 of the top 8 are true winners (random: 0.8); 7 of 8 sold in the top half.**

| ![0737224001](gallery/0737224001.jpg) | ![0824148001](gallery/0824148001.jpg) | ![0797524001](gallery/0797524001.jpg) | ![0839158001](gallery/0839158001.jpg) | ![0764598002](gallery/0764598002.jpg) | ![0763673002](gallery/0763673002.jpg) | ![0761296004](gallery/0761296004.jpg) | ![0737224002](gallery/0737224002.jpg) |
|---|---|---|---|---|---|---|---|
| #1 **WIN** | #2  | #3  | #4  | #5  | #6 **WIN** | #7 **WIN** | #8 **WIN** |
| Holly Thong Mynta 2p | Chrissie Padded Soft B | Norman padded softbra | Peach bandeau | Clemenza soft bra | Holly Push Bralette w. | Fissa set bra + bottom | Holly Thong Mynta 2p |
| pred 671 / actual 1574 (#4), day1-2 4 | pred 591 / actual 466 (#22), day1-2 4 | pred 549 / actual 182 (#44), day1-2 6 | pred 507 / actual 831 (#11), day1-2 11 | pred 482 / actual 326 (#31), day1-2 13 | pred 444 / actual 2074 (#1), day1-2 6 | pred 429 / actual 1346 (#6), day1-2 2 | pred 425 / actual 2008 (#2), day1-2 3 |

### Jersey fancy (68 launches, 6 winners, 22,984 units in weeks 2-8)

**Before launch (W=0): 3 of the top 8 are true winners (random: 0.7); 4 of 8 sold in the top half.**

| ![0820868001](gallery/0820868001.jpg) | ![0828933003](gallery/0828933003.jpg) | ![0733101004](gallery/0733101004.jpg) | ![0820868002](gallery/0820868002.jpg) | ![0857880001](gallery/0857880001.jpg) | ![0733101002](gallery/0733101002.jpg) | ![0820868003](gallery/0820868003.jpg) | ![0794494003](gallery/0794494003.jpg) |
|---|---|---|---|---|---|---|---|
| #1  | #2  | #3 **WIN** | #4  | #5 **WIN** | #6 **WIN** | #7  | #8  |
| Jalin Party | Mignon body | Patricia | Jalin Party | Mira body | Patricia | Jalin Party | Minnie body |
| pred 930 / actual 138 (#49) | pred 802 / actual 105 (#53) | pred 730 / actual 1043 (#3) | pred 694 / actual 159 (#46) | pred 628 / actual 1710 (#1) | pred 626 / actual 1570 (#2) | pred 592 / actual 43 (#63) | pred 553 / actual 514 (#15) |

**After 2 days of sales (W=2): 3 of the top 8 are true winners (random: 0.7); 5 of 8 sold in the top half.**

| ![0857880001](gallery/0857880001.jpg) | ![0820868001](gallery/0820868001.jpg) | ![0733101002](gallery/0733101002.jpg) | ![0820671002](gallery/0820671002.jpg) | ![0820868002](gallery/0820868002.jpg) | ![0828933003](gallery/0828933003.jpg) | ![0733101004](gallery/0733101004.jpg) | ![0818024002](gallery/0818024002.jpg) |
|---|---|---|---|---|---|---|---|
| #1 **WIN** | #2  | #3 **WIN** | #4  | #5  | #6  | #7 **WIN** | #8  |
| Mira body | Jalin Party | Patricia | Carmen top | Jalin Party | Mignon body | Patricia | Toulon jumper |
| pred 1338 / actual 1710 (#1), day1-2 37 | pred 1274 / actual 138 (#49), day1-2 12 | pred 1118 / actual 1570 (#2), day1-2 13 | pred 1046 / actual 648 (#11), day1-2 14 | pred 961 / actual 159 (#46), day1-2 13 | pred 925 / actual 105 (#53), day1-2 8 | pred 868 / actual 1043 (#3), day1-2 4 | pred 750 / actual 644 (#12), day1-2 8 |

## What the model "sees"

These notes come from looking at the photos above. They describe what the model's picks have in common, not the
model's internals.

- **Hits are wearable versions of the season's look.** Before launch, the winners it catches are simple, long-sleeved,
  high-necked shapes in neutral or classic colours: a grey and a red mock-neck jumper (Cinderella, Peg), a glitter
  mock-neck top (Patricia, #2 and #3 in the department), a plain black mock-neck body (Mira, #1). In lingerie it's a
  black lace thong two-pack (Holly, #2 and #4). These are items many customers can wear, sold in the colours most
  customers buy.
- **Confident misses are statement versions of the same trend.** The model knows *what* is in season: glitter for
  party season, animal and botanical prints, satin, lace. But it can't tell the wearable version from the statement
  one. The glitter *sleeveless V-neck* tank (Jalin Party, ranked #1, true #49 of 68) uses the same fabric as the
  winning Patricia top. A puff-sleeve polka-dot body, a zebra-print slip dress, an emerald satin wrap dress, a
  frilled lace bralette and a ribbed knit skirt were all ranked in the top 8 and sold in the bottom half.
- **It recognises a style line.** Several colours of the same product sit together in the ranking: three Holly thong
  colours, three Paris tunics, three Jalin tops. The photo and the earlier colours' sales pull a whole line up together.
  That works when the line is a hit (Holly) and fails together when it isn't (Paris tunic, Jalin).
- **Dresses are the hard case.** None of the top 8 dresses was a winner, before launch or after 2 days. The model
  favoured bold all-over prints (florals, snake, zebra); the dress winners were spread across shapes it ranked lower.
  It's the department where a single photo says least about fit and drape.
- **Two days of sales fix part of it.** At W=2 knitwear goes from 5 to 7 of 8 in the top half, lingerie from 6 to 7,
  and lingerie's true #1 (a Holly push-up bralette with 6 sales in two days) enters the list. Early sales still can't
  rescue a line the photo likes but customers don't: two Jalin tops stay in jersey's top 5.

For a buyer: before launch, use the ranking as a **shortlist of what fits the season**, then let the first days of
sales decide between the wearable and the statement version. The photo knows what's in fashion; the customers show
which version of it sells.
