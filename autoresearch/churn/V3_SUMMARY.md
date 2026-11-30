# Churn loop v3 (C6–C146): one-page summary

*H&M's public purchase log as a stand-in for a fashion retailer, and a Villoid-sized replica (online only, 2% of
customers, five disjoint samples). Sources: **CN §n** = `CASE_NUMBERS.md` section n; **R: …** = `REPORT.md` section.
Euro figures assume a win-back rate, 50% margin and (from §10 on) 35% returns; none is a measured effect.*

## What the loop tried, and what it kept

- **The churn model** (P(no purchase in 56 days), six rolling dates incl. COVID). Kept, in order of size:
  - neighbours' past churn at the same postal code (+0.003);
  - the same window last year (+0.001);
  - DART boosting (+0.0009);
  - the market's state at the date (+0.0008);
  - what other buyers of the same products did (+0.0006).

  Final PR-AUC 0.830, against 0.770 for RFM regression and 0.725 for recency (R: Result; R: What moved the needle).
  Not kept: image taste, sequence features, stacking, survival and segment models (R: What moved the needle);
  classic lifetime variants (CN §20), a GRU (CN §22), one model on lost value (CN §26). A pre-registered simpler
  model without season, DART and market state was rejected (−0.0019 on the six dates), so the default stays
  (CN §29).
- **Whom to contact.** Ranking by expected lost value = P(churn) × recent spend, not by P(churn), was kept: a 10% list
  then holds 33% of the value at risk, against 7% (R: The biggest lever is not the model).
- **The programme on the replica.** At 10% win-back:
  - a 5% list is worth €3.7k per 1,000 contacts (CN §1);
  - a year of 4-weekly lists €19.5k (CN §3);
  - with a day-14 second-purchase email €33.9k (CN §5), €22.0k net of returns (CN §10).
  - Reaching customers through consent: 0.86% of net revenue with email to the consented only, 1.31% with paid
    social for the rest (CN §12). A premium-shaped base earns 1.2–2.3% on the same terms (one sample, CN §31).
- **The simple implementation.** BG/NBD × trailing spend earns the same as the full model (€22.1k against €22.0k)
  at 0.25 s a refit instead of 44 s (CN §17). Keep an even 4-weekly rhythm (CN §18).

## What surprised

- **The model hardly moves the money.** A model trained on all of H&M ranks the replica better (+0.007 PR-AUC) but
  adds €231 a year (CN §23). One model on lost value ranks worse (CN §26). The money is set by trailing spend and
  by how many customers can be reached.
- **Reach beats finesse.**
  - With a flat win-back, emailing 54% of the base earns 2.41% of revenue (CN §9), against 1.29% for the 5% list
    (CN §5).
  - Consent is the binding limit: an extra consented customer is worth about €2.2 a year at 10% (CN §30), and
    raising consent from 38% to 60% adds about €9.5k (CN §30).
  - Choosing actions per customer adds nothing until uplift is known (CN §27).
- **The churn level is the weak spot.** It missed by 7–11 points across the COVID windows (CN §28). ±10 points
  move a window's value at risk by −21% / +24% (CN §29). A first-week re-check catches only 4 of 12 large misses
  (CN §29), so budget a range.
- **Who gets left out.** 64% of the value at risk sits with customers without the newsletter flag (CN §12). On H&M,
  store-only shoppers get 1.9% of the list but hold 14% of the value at risk (CN §25).

## What held up

- **Across the five samples:**
  - PR-AUC 0.849–0.852 (CN §1);
  - €3.7k–€3.8k per 1,000 contacts (CN §1);
  - €19.1k–€20.1k a year for the lists (CN §3);
  - €33.0k–€34.5k for the combined programme (CN §5);
  - BG/NBD within −0.5% to +0.8% of the full model (CN §17).
- **In a fresh copy of the code with an empty cache,** all 17 headline numbers came out exact (CN §24).
- **On four dates never used in development** the lead over RFM held: +0.055 against +0.060 on H&M, and +0.042
  against +0.038 on the replica (CN §28).
  - Of the kept model steps only neighbours and attributes held clearly. Same season, DART and market state were
    noise there (CN §28), so read their gains above as unconfirmed.
  - The early-winner loop's six-part keep rule, now this loop's rule, would have flagged those three (CN §29).
- **What did not:** whether contact works at all. A +3-point nudge effect takes 45 weeks to enrol at 50/50 (CN §14);
  every euro above is an assumed win-back.

## Three data sources a real retailer should add first

1. **Randomised contact outcomes:** holdout results per wave, by channel and offer, with opens, clicks and
   real consent.
   - They are the only way to learn uplift. With uplift known, choosing the action per customer adds 11–15% under
     two of the three uplift shapes (CN §27).
   - A moderate engagement signal adds €2.6k a year (CN §6).
2. **Returns per order.** With basket-level returns instead of a flat 35%, the list's reach falls from 20.3% to
   16.0% (CN §10).
3. **Browsing and service contacts.** Loyal customers who stop are invisible in purchases: PR-AUC 0.24–0.35 within
   the segment (R: Where the model is blind). Purchase data runs out of signal at about 0.83 (R: What moved the
   needle).
