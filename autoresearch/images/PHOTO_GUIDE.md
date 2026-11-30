# Product photos and descriptions: what H&M's sales can and cannot tell a content team

*E14, Nov 2026. 48,179 H&M launches Mar 2019 – Jul 2020, units sold in weeks 2–8. Every number here is an association
in historical data, not the effect of changing a photo or a text. Intervals are 95% from a bootstrap over products.*

**Bottom line.** H&M shoots every product the same way: one packshot on light grey, garment laid flat or hung, no
model and no scene. With almost no variation in photo style, this data cannot say whether on-model, close-up or styled
photos sell more. The differences a quick dashboard would show are product mix, not photography. Descriptions do vary,
but no copy choice is linked to clearly higher sales. To learn what content works, a retailer has to create the
variation itself and test it.

## Photos

| What we compared (like for like: product type × price band × season, plus department) | Weeks 2–8 units | Colours of the same product |
|---|---|---|
| "On a model" vs flat lay (zero-shot label) | −1% [−6, +5] | −4% [−10, +2] |
| Garment fills more of the frame (top vs bottom third within product type) | +1% [−2, +4] | +4% [−1, +10] |
| Light vs dark garment in the photo (top vs bottom third of brightness) | **−16% [−18, −14]** | **−8% [−14, −1]** |
| Tinted / coloured background (67 launches) | −33% [−55, −5] | −15% [−46, +22] |

- **The style labels are category proxies.** Text-prompted CLIP (ViT-L-14) labels for on-model, hanger, close-up,
  back view, packaging and styled outfit were audited on contact sheets (`sheets/`). Even the 0.5% most "person-like"
  photos are flat lays. "Close-up" picks out sunglasses and earrings, "hanger" strappy bras and camis, "styled" jewellery
  sets and kids' outfit sets. Taken at face value, the raw numbers would have said "hanger shots sell 8% less" and
  "full-body model shots 15% less". These are differences between categories, not between photo styles.
- **Old photo conventions flag stale stock.** H&M's pre-2018 photos are on pure white. Articles with such photos
  that "launch" in the data are old stock first seen late: median 0 units, against 34 for real launches. Raw, they
  look like "white backgrounds sell 95% less". They were removed from every comparison.
- **Light colours sell less, but not because the photo is hard to read.** Light garments on the light grey background
  sell 16% less than dark ones of the same type, price and season, and 8% less than darker colours of the same
  product. They are also more common among the pre-launch model's top-ranked flops (risk ratio 1.15 [1.06, 1.25]).
  But the model ranks light garments as accurately as dark ones (Spearman 0.355 vs 0.339). So this is colour demand,
  a buying question. A higher-contrast shot for light items is cheap to test, but nothing here says it will help.
- **Framing** (how large the garment is in the frame) shows no association between colours of the same product.

## Descriptions

H&M copy is a short spec (median 23 words, for example "Jersey top with narrow shoulder straps.").
- **Length:** −2.8% units per +10 words [−4.3, −1.2]; longest vs shortest third −5% [−9, −2]. Longer texts belong to
  more complex designs, so do not read this as "cut the copy".
- **Material and fit words:** no association (material: −0.5% per word [−1.8, +0.8]; fit: −0.3% [−1.5, +0.9]).
  Descriptions with 2+ fit words are slightly less common among the model's flops (risk ratio 0.91 [0.85, 0.97]).
  That is weak evidence that a clear fit description helps.
- **Sustainability wording** (organic, recycled, Tencel; 11% of launches): −3.5% [−8.9, +1.8], no lift.
  "Organic" +7% [−2, +18], "recycled" −4% [−12, +3].
- **Occasion words** are rare (3%, mostly "sports"): −15% [−25, −4], mainly a sportswear effect.
- **Word screen** (286 words, false-discovery control): 80 words are linked to sales, but they name design features.
  Lapels, notch, buttoned, belt and tie go with more sales; layered, decorated, embroidery, beads and UV-protective
  with fewer. That is a lesson for merchandising, not for copywriting.

## Checklist for a content team

1. **Compare like with like before believing any photo or copy "effect".** Match on product type, price band and
   season, and compare colours of the same product where possible. Most raw gaps here were category or product age.
2. **Audit automatic photo labels by eye** before analysing them. Contact sheets of 32 photos per label caught
   every bad label here.
3. **Keep descriptions short, factual and explicit about fit.** There is no evidence that longer copy or
   sustainability wording lifts sales.
4. **Treat light-coloured items as a buying question first.** A contrast test is cheap, but the data does not
   predict a win.
5. **To learn what photo style works, create the variation:** split traffic between on-model and flat lay for the
   same products, log the photo style of every article, and measure conversion per product view, not units sold.
6. **If a model scores photos across brands, keep backgrounds consistent or check the model first.** An H&M-trained
   image score drops by 2–5 standard deviations on a white, beige or dark background, because H&M's only white
   backgrounds are old stock (E15 in `REPORT.md`). Framing changes are harmless.

## Caveats

Correlational: H&M chooses its photos and copy per product, and the choice can track things we cannot see (range
role, marketing, stock depth). H&M only, one photo per article, units rather than conversion, stock-outs invisible,
and part of the period under COVID. The zero-shot labels were audited on samples, not hand-labelled. Details:
`content_photo.txt`, `content_desc.txt`, `content_misses.txt`, `content_words.csv`; code: `content_analysis.py`.
