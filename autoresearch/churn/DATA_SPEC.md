# Data spec for Villoid: what the retention pipeline needs (C149)

*For Villoid's data and CRM leads. The tables and columns the retention pipeline (`retention_pipeline.py`, the value
list, the day-14 nudge, the holdout tests) needs from Villoid's systems. For each: who needs it on day one, how
often to refresh it, how much history, and which result in `CASE_NUMBERS.md` (CN §n) each field feeds. The H&M
data lacked returns, consent dates, a contact log and point-in-time customer attributes. Those gaps are why
several case figures are still assumptions.*

## At a glance

| table | day one? | refresh | minimum history | feeds |
|---|---|---|---|---|
| order lines (with returns) | **yes** | nightly, before the weekly run | **6 months** for BG/NBD × spend; **14 months** for the full model; 20 months for the same-season features | the list and its money (CN §1, §3, §5, §17), the nudge (CN §4), returns (CN §10), the level (CN §21, §28) |
| consent per channel | **yes** | at every send, at least nightly | current state plus change dates | who can be emailed (CN §12, §13, §30, §31) |
| contact log with arm | **yes**, from the first send | at every send; opens and clicks nightly | from the first wave | the cap, the holdout tests, unsubscribes (CN §3, §13, §14), later uplift (CN §27) |
| customers | id and first-order date on day one; the rest later | nightly, with change dates | all customers ever | age, postal code, club flags (CN §28, C148), fairness checks (CN §25) |
| products | for the nudge email on day one | nightly or weekly | all articles sold in the history window | the email's content (CN §11), mix and co-buyer features (C148 step 4) |
| engagement, service contacts | later | nightly | 6+ months before use | loyal customers who stop (REPORT: Where the model is blind), the engagement signal (CN §6) |

C148 (`analysis_datasets.md`) gives what each later source adds to the money.

## 1. Order lines, with returns (day one)

One row per item sold. Orders can be a separate header table with the same keys.

| column | type | needed for |
|---|---|---|
| `order_id`, `line_id` | id | de-duplication; basket-level returns |
| `customer_id` | id, stable across channels | everything; one customer must keep one id |
| `order_ts` | timestamp | purchase days, recency, the 56-day outcome, first-purchase date for the nudge (CN §4, §19) |
| `channel` | web / app / store | channel mix; the list's channel skew (CN §25) |
| `article_id` | SKU (style × colour × size) | product and co-buyer features; the nudge email (CN §11) |
| `quantity`, `unit_price_paid` | number, currency | trailing spend, which sets the value at risk and most of the money (CN §17, §26) |
| `full_price` | currency, at the time of sale | discount share and price vs full price (mix features) |
| `returned_qty`, `return_ts` | number, timestamp | **net value at risk.** Today a flat 35% is assumed; basket-level returns cut the list's reach from 20.3% to 16.0% (CN §10) |
| `currency`, `country` | code | money in one currency; market-level signals |

- **History:**
  - 6 months is the floor by construction, because the value at risk uses 180 days of spend. It is untested: no
    run here used less than 13 months.
  - 14 months for the full model: four 56-day training cutoffs behind the date, each with 180 days of history.
  - About 20 months before the same-window-last-year features are complete.
  - 12 months for the same-weeks-last-year level (CN §21).
  - Keep everything since launch: first-purchase dates define new customers for the nudge.
- **Refresh:** nightly, complete for the day before the weekly scoring run. Returns arrive late, so re-load the
  last 60 days each night.

## 2. Consent per channel, with dates (day one, legally required)

One row per customer, channel and change.

| column | type | needed for |
|---|---|---|
| `customer_id` | id | join |
| `channel` | email / sms / push / ad-audience | who each channel may reach (CN §9, §12) |
| `status` | opt-in / opt-out | the send decision |
| `valid_from`, `valid_to` | timestamps | consent at the moment of each wave; unsubscribe rates (CN §13); what consent is worth (CN §30) |
| `source` | checkout / preference centre / campaign | measuring opt-in campaigns (C145) |

- **This replaces the newsletter-flag proxy.** The case's consent figures (38% consented, 64% of the value at risk
  unreachable by email) rest on that proxy (CN §12).
- **Refresh:** read at send time; never send on a stale copy.

## 3. Contact log with arm (day one, from the first send)

One row per customer and contact.

| column | type | needed for |
|---|---|---|
| `customer_id`, `contact_ts` | id, timestamp | the 28-day cap on both arms (CN §3) |
| `programme` | value list / nudge / dormant | separating the programmes' money (CN §5, §15) |
| `wave_id` | id | one list per wave |
| `arm` | treated / holdout | **the only measurement of win-back**, the assumption behind every euro (CN §1, §14) |
| `channel`, `offer` | email / sms / social; none / voucher amount | channel costs and voucher tests (CN §9, §27) |
| `delivered`, `opened`, `clicked`, `unsubscribed` | flags with timestamps | unsubscribes (CN §13); the engagement signal (CN §6) |

- **The holdout must be drawn before the send** and kept persistent, as a hash of the customer id
  (`retention_pipeline.py` does this). Holdout customers are logged too, with no contact.
- **Refresh:** written by the send itself; opens and clicks synced nightly.

## 4. Customers (id and first order on day one; attributes later)

| column | type | needed for |
|---|---|---|
| `customer_id`, `created_ts`, `first_order_ts` | id, timestamps | the base; new-customer flags |
| `birth_year` | year | age (C148 step 2; the fairness table, CN §25) |
| `postal_code` | code | neighbours' churn (C148 step 3), and a check for placeholder codes (CN §25) |
| `club_status`, `club_join_ts` | status, timestamp | club flags (C148 step 5) |
| `status`, `deleted_ts` | active / closed | excluding closed accounts |

- **Point in time, not a snapshot.** Keep `valid_from` / `valid_to` for every attribute that changes. The H&M
  attributes were a snapshot from the end of the data, which the model card flags as a possible leak.
- **Refresh:** nightly.

## 5. Products (for the nudge email on day one)

| column | type | needed for |
|---|---|---|
| `article_id`, `style_id`, `colour` | ids | other colours of the first order's styles in the second-purchase email (CN §11) |
| `department`, `product_group`, `category` | codes | department best sellers (CN §11); the mix features (C148 step 4) |
| `launch_ts` | timestamp | a fading-department signal; new arrivals |
| `full_price` (history) | currency, with dates | discount share when order lines lack it |
| `image_url` | link | optional: image features did not help (REPORT: What moved the needle) |

- **Refresh:** nightly or weekly. Keep discontinued articles, because past orders refer to them.

## Later: engagement and service contacts

- **Web and app sessions:** customer id, timestamp, pages or products viewed.
- **Service contacts:** customer id, timestamp, reason, outcome.
- **Return reasons.**

These are where the loyal customers who stop could show up, because purchase data cannot see them (PR-AUC 0.24–0.35
within the segment, REPORT: Where the model is blind). Collect at least 6 months before testing them as features.

## What the pipeline does not need

- Payment details.
- Names, e-mail addresses or phone numbers in the analysis tables. The send system resolves `customer_id` to an
  address.
- Free-text fields.

Keep the analysis tables pseudonymous. Only aggregates leave them (CN §25 reports only shares).
