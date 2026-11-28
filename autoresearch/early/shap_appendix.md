# Appendix: why the model made its day-1 calls (Jun-Jul 2020 launches, after 1 day of sales)

Top 3 drivers per product from the model's SHAP values: ↑ pushes the forecast up, ↓ down. 'Outcome' is the product's actual rank in its department over weeks 2-8 (top 10% = winner, bottom 20% = loser).

## 20 most confident winners

| product | department | day-1 units | driver 1 | driver 2 | driver 3 | outcome |
|---|---|---|---|---|---|---|
| Pluto RW slacks (1) | Trouser | 5 | ↑ product photo | ↑ sales vs similar launches this week | ↑ pattern | winner |
| Sonja top | Jersey fancy | 1 | ↑ product photo | ↑ share bought online | ↑ price vs the department | middle (top 22%) |
| Sporty spice top | Swimwear | 19 | ↑ colour | ↑ sales vs similar launches this week | ↑ product photo | winner |
| Tuna Short | Dress | 9 | ↑ product photo | ↑ sales vs similar launches this week | ↑ price vs the department | winner |
| V-neck strap top 2-pack | Jersey Basic | 10 | ↑ product photo | ↑ colour | ↑ sales vs similar launches this week | winner |
| Charlie top Conscious | Jersey | 8 | ↑ product photo | ↑ price vs the department | ↑ sales vs similar launches this week | loser |
| Melrose | Blouse | 2 | ↑ product photo | ↑ share bought online | ↑ price vs the department | middle (top 53%) |
| Alison AOP Shirt Dress | Dresses | 9 | ↑ product photo | ↑ sales vs similar launches this week | ↑ section | middle (top 32%) |
| Queen Sweater | Basic 1 | 14 | ↑ sales vs similar launches this week | ↑ pattern | ↓ department's normal level for the month | middle (top 58%) |
| Bird ss | Tops Fancy Jersey | 22 | ↑ product photo | ↑ sales vs similar launches this week | ↑ colour | loser |
| LANA seamless HW tigths | Ladies Sport Bottoms | 15 | ↑ product photo | ↑ colour | ↓ share bought online | winner |
| Sunspot Seamless Crop Top | Ladies Sport Bras | 6 | ↑ product photo | ↑ department's normal level for the month | ↑ colour | middle (top 18%) |
| Orlando Push Melbourn | Expressive Lingerie | 21 | ↑ product photo | ↑ sales vs similar launches this week | ↑ colour | winner |
| Skinny HW Ankle Queens | Denim Trousers | 3 | ↑ share bought online | ↓ product photo | ↑ price vs the department | middle (top 41%) |
| Rachel LS TVP | Tops Knitwear | 4 | ↑ product photo | ↑ best earlier colour's sales | ↑ colour | middle (top 11%) |
| Coachella padded softbra | Casual Lingerie | 8 | ↑ product photo | ↑ sales vs similar launches this week | ↑ colour | winner |
| Toya Dress | Dress | 7 | ↑ product photo | ↑ sales vs similar launches this week | ↑ department's normal level for the month | winner |
| JUST PINK DRESS(1) | Jersey | 10 | ↑ sales vs similar launches this week | ↑ price vs the department | ↑ best earlier colour's sales | middle (top 22%) |
| ONA MIDI SKIRT | Skirts | 7 | ↑ sales vs similar launches this week | ↑ product photo | ↑ section | winner |
| KELLY SHIRT S.1 | Tops Woven | 25 | ↑ product photo | ↑ sales vs similar launches this week | ↑ best earlier colour's sales | loser |

9 of 20 calls right.

## 20 most confident losers

| product | department | day-1 units | driver 1 | driver 2 | driver 3 | outcome |
|---|---|---|---|---|---|---|
| Minnie shorts | Basic 1 | 1 | ↓ product photo | ↓ day-1 revenue | ↓ photo style | loser |
| Elsie top | Kids Girl Jersey Fancy | 1 | ↓ product photo | ↓ earlier colours' sales | ↑ share bought online | middle (top 34%) |
| Dandelion | Dresses | 3 | ↓ product photo | ↓ colour | ↓ share bought online | middle (top 23%) |
| Violet LS | Tops Fancy Jersey | 1 | ↓ product photo | ↓ sales vs similar launches this week | ↓ section | middle (top 61%) |
| Didi dress | Dress | 1 | ↓ price vs the department | ↓ product photo | ↓ price | loser |
| Flirty Solbritt bracelet | Jewellery | 1 | ↓ share bought online | ↓ product photo | ↓ product type | middle (top 72%) |
| Glamping | Jersey Basic | 1 | ↓ product photo | ↓ day-1 revenue | ↓ sales vs similar launches this week | loser |
| Cancun frill top | Ladies Sport Bras | 1 | ↓ colour | ↓ product photo | ↓ sales vs similar launches this week | loser |
| Hedda price dress | Young Girl Jersey Fancy | 1 | ↓ product photo | ↓ earlier colours' sales | ↑ share bought online | middle (top 54%) |
| Ritva dress | Jersey fancy | 1 | ↓ price vs the department | ↓ price | ↓ department's normal level for the month | loser |
| SHAKE IT IN BRIEF brief | Swimwear | 1 | ↓ product photo | ↓ department's normal level for the month | ↑ share bought online | loser |
| TESSA TIERED BLOUSE | Tops Woven | 2 | ↓ product photo | ↓ share bought online | ↓ launch weekday | loser |
| Luna aliceband | Hair Accessories | 1 | ↓ price vs the department | ↓ share bought online | ↑ product photo | middle (top 62%) |
| MEL DRESS. | Jersey | 2 | ↓ price vs the department | ↓ share bought online | ↓ sales vs similar launches this week | middle (top 35%) |
| 2P Jersey leggings | Baby basics | 1 | ↓ product photo | ↓ colour | ↓ earlier colours' sales | loser |
| Nelia rib tank | Basic 1 | 1 | ↓ colour | ↓ share bought online | ↓ department's normal level for the month | middle (top 57%) |
| FT Backstreet boys top | Blouse & Dress | 1 | ↓ product photo | ↑ share bought online | ↓ section | loser |
| Cool Extra earring | Jewellery Extended | 1 | ↓ product photo | ↓ earlier colours' sales | ↓ best earlier colour's sales | middle (top 40%) |
| TOM TANK | Kids Boy Jersey Fancy | 1 | ↓ product photo | ↓ earlier colours' sales | ↓ colour | middle (top 31%) |
| Caputo Push Harlow Top | Expressive Lingerie | 1 | ↓ product photo | ↓ sales vs similar launches this week | ↓ section | loser |

10 of 20 calls right.

## What drives day-1 calls overall (mean |SHAP|, share of total)

- product photo: 14%
- share bought online: 12%
- photo style: 8%
- sales vs similar launches this week: 7%
- price vs the department: 7%
- colour: 6%
- department's normal level for the month: 5%
- product type: 4%
- section: 3%
- launch weekday: 3%
