# Retention at Villoid: what to do in the first 90 days

*For Villoid's commercial and CRM leads. Every figure comes from `CASE_NUMBERS.md` (section in brackets), measured on
a replica of Villoid built from H&M's online customers, five samples. Nobody yet knows how many lapsing customers
an email wins back; the money is shown at 5, 10 and 20%.*

## The decision

Start two emails now, keep a holdout from day one, and measure before spending on vouchers or paid media.

1. **A retention email every 4 weeks** to consented customers, ranked by expected lost value: likelihood of lapsing ×
   recent spend. The ranking finds 20.4% of the value at risk with 5% of the customers [§1]. Hold out a stable 10%,
   and cap contact at once per 28 days, counting the holdout too [§3]. A simple model is enough to start: BG/NBD ×
   recent spend, refitted monthly from the order table alone, brings the same money as the full model (1.29% of net
   revenue at 10%) [§17]. Send evenly every 4 weeks; a calendar picked with hindsight gains about 1% [§18].
2. **A day-14 second-purchase email** to new customers who have not come back. Show their first order again, its
   other colours and the department's best sellers. 11% of those who return buy one of the 12 items shown, and the
   site's best sellers score a tenth as well (MAP@12 0.0039 against 0.0335) [§11].
3. **No vouchers to whole segments.** They break even only at a 23–39% win-back [§2]. A voucher on the value list
   needs about a 10% win-back once returns are counted [§10]: test it there, later.

## What it is worth a year

| | 5% win-back | 10% | 20% | source |
|---|---|---|---|---|
| Email to consented customers only (38% of the active), net of 35% returns | €7.4k | €14.8k | €29.6k | §12 |
| … plus paid social at €1 per reached customer for the rest | €8.0k | €22.5k | €59.7k | §12 |
| Share of net revenue, the two rows above | 0.43–0.47% | 0.86–1.31% | 1.73–3.49% | §12 |
| Ceiling: everyone emailable, no returns | €31.7k | €63.6k | €127.3k | §9 |

**Assumptions behind every row:**
- 50% gross margin; email €0.002 and paid social €1 per reached customer [§9].
- The same win-back however deep the list goes, which flatters deep lists.
- Returns a flat 35% [§10]. If returns rise with basket size, the year is about 9% lower at the same average
  (€20.1k against €22.0k) [§10].
- The newsletter flag stands in for email consent [§12]. It is a proxy, not a consent record.

The sober headline is **about €15–23k a year at a 10% win-back, 0.9–1.3% of net revenue** [§12].

## The first 90 days

- **Weeks 0–2: set up the data.**
  - Log every contact with its arm (treated or holdout).
  - Log returns per order line.
  - Record consent per channel.
  - Fix the holdout salt.
- **Week 2: launch both emails.**
  - Run the value list as a time-limited 50/50 for its first waves. A 5-point lift reads after about 5 weeks of
    the weekly list [§14].
  - Then keep the standing 10% holdout. That holdout alone needs 88 weeks to see a 2-point lift [§14].
- **Week 2: start the nudge as a 50/50 test.** A 10-point lift reads out by week 12, a 5-point lift by week 25 [§14].
- **Weeks 6–12: test weekly against 4-weekly** on consented customers. With the 28-day cap, the weekly list reaches
  each customer about every 5 weeks instead of every 8. That is worth €18.5k against €14.7k a year at 10% [§13].
  Unsubscribes at 0.5% per email barely change it (€18.2k) [§13], but a falling response to frequent email would,
  and only the test shows that.
- **Paid social: hold until a win-back is measured.** At €1 per reached customer it adds €7.7k a year at a 10% win-back,
  and almost nothing at 5% [§12].
- **Later, not in the first 90 days: the dormant base.** Customers gone 6–12 months add a quarterly win-back email
  to their top 10%: about €6.0k a year at 10% if they respond like active customers [§15]. Only a third of that
  list carries the newsletter flag [§15], and nothing ranks them well. Test it once the two main emails run.

## What to measure, and when it reads out

| question | how | first readout |
|---|---|---|
| Does the retention email win customers back? | 50/50 on the value list, then the 10% holdout | about 5 weeks for a 5-point lift [§14] |
| Does the day-14 nudge work? | 50/50 of new customers still waiting at day 14 | week 12 for +10 points, week 25 for +5 [§14] |
| How much do the list's customers return? | returns per order line | the first month of data |
| Is weekly better than 4-weekly? | 50/50 on consented customers | after a few waves |

## What would raise the estimate

- **More consent.** Customers without the newsletter flag hold 64% of the value at risk [§12]. Email to the
  consented brings €14.8k at 10% after returns [§12]; reaching everyone by email moves the year toward the €63.6k
  ceiling, which is before returns [§9].
- **A measured win-back above 10%.** The money scales with it: €14.8k at 10%, €29.6k at 20% [§12].
- **Lower returns.** At 25% instead of 35%, the programme rises from €22.0k to €25.4k at 10% [§10].
- **Email engagement data** (opens, clicks). It sharpens the list: about €2.6k more a year (simulated) [§6].
- **A nudged second purchase that lasts.** New customers who come back in days 15–70 spend €159 in the next year,
  against €68 for comparable ones who don't [§19]. If a nudge bought even part of that gap, the nudge is worth more
  than its 56-day value. This is an association and a ceiling; following the nudge test's two arms for 12 months
  measures it.
- **A premium customer base**, with larger baskets and longer gaps. It is worth 35–60% more per contact (€5.0k /
  €6.0k against €3.7k per 1,000) [§8], but should then be judged on 6 months, not 56 days [§8]. Scored that way,
  with everyone reachable, the programme brings 1.82–2.50% of net revenue at 10%, against 1.43% for the standard
  replica [§16].
