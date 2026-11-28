# C84: basket structure, Villoid replica (online only)

445,417 lines in 111,180 baskets (customer × day). Lines per basket: mean 4.01, median 3; distinct articles: mean 3.51. Basket value: mean €49.0, median €31.2 (1 price unit = 4,700 NOK, 11.5 NOK/EUR). 70% of baskets hold 2+ distinct articles and carry 89% of the value.

## Items per basket

| lines | share of baskets | share of value | mean value | distinct articles |
|---|---|---|---|---|
| 1 | 25.2% | 8.3% | €16.2 | 1.00 |
| 2 | 22.0% | 12.1% | €26.8 | 1.84 |
| 3 | 14.2% | 10.7% | €37.2 | 2.77 |
| 4–5 | 16.9% | 18.2% | €52.6 | 3.93 |
| 6–10 | 15.2% | 27.4% | €88.3 | 6.41 |
| 11+ | 6.4% | 23.4% | €178.5 | 12.79 |

## Department pairs

Of the baskets with 2+ distinct articles, 84% span two or more departments (mean 3.18 departments).

Pairs with at least 30 baskets: 2,689. Highest lift:

| pair | baskets with both | lift |
|---|---|---|
| Blazer S&T (Menswear) + Trouser S&T (Menswear) | 55 | 295.1 |
| Baby Girl Jersey Fancy (Baby/Children) + Baby Girl Woven (Baby/Children) | 32 | 265.8 |
| Baby Boy Jersey Fancy (Baby/Children) + Baby Boy Woven (Baby/Children) | 48 | 203.5 |
| Kids Girl Jersey Fancy (Baby/Children) + Kids Girl Jersey Basic (Baby/Children) | 59 | 186.6 |
| Kids Girl Dresses (Baby/Children) + Kids Girl Jersey Fancy (Baby/Children) | 76 | 180.2 |
| Kids Girl Jersey Fancy (Baby/Children) + Kids Girl Denim (Baby/Children) | 41 | 176.8 |
| Kids Boy Jersey Fancy (Baby/Children) + Kids Boy Knitwear (Baby/Children) | 32 | 168.9 |
| Kids Boy Jersey Fancy (Baby/Children) + Kids Boy Jersey Basic (Baby/Children) | 76 | 161.0 |
| Kids Girl Jersey Fancy (Baby/Children) + Kids Girl Knitwear (Baby/Children) | 48 | 157.0 |
| Kids Boy Jersey Fancy (Baby/Children) + Kids Boy Denim (Baby/Children) | 59 | 151.1 |
| Shorts (Menswear) + Shorts (Menswear) | 40 | 142.0 |
| Young Girl Trouser (Baby/Children) + Young Girl Denim (Baby/Children) | 56 | 128.8 |

Most common pairs:

| pair | baskets with both | share of baskets | lift |
|---|---|---|---|
| Basic 1 (Divided) + Jersey Basic (Ladieswear) | 2,441 | 2.20% | 2.6 |
| Jersey fancy (Ladieswear) + Jersey Basic (Ladieswear) | 2,073 | 1.86% | 2.1 |
| Ladies Sport Bottoms (Sport) + Ladies Sport Bras (Sport) | 1,845 | 1.66% | 11.4 |
| Blouse (Ladieswear) + Jersey fancy (Ladieswear) | 1,750 | 1.57% | 2.2 |
| Jersey fancy (Ladieswear) + Basic 1 (Divided) | 1,623 | 1.46% | 1.8 |
| Jersey fancy (Ladieswear) + Trouser (Ladieswear) | 1,608 | 1.45% | 1.7 |
| Trouser (Ladieswear) + Trousers (Divided) | 1,559 | 1.40% | 2.0 |
| Blouse (Ladieswear) + Trouser (Ladieswear) | 1,518 | 1.37% | 1.9 |

## Product-group pairs

Of the baskets with 2+ distinct articles, 66% span two or more product groups.

Pairs with at least 30 baskets: 48. Highest lift:

| pair | baskets with both | lift |
|---|---|---|
| Underwear + Unknown | 538 | 3.5 |
| Accessories + Bags | 31 | 3.1 |
| Socks & Tights + Unknown | 74 | 2.5 |
| Nightwear + Socks & Tights | 228 | 2.4 |
| Socks & Tights + Underwear | 875 | 2.2 |
| Nightwear + Underwear | 981 | 2.0 |
| Accessories + Shoes | 1,260 | 1.6 |
| Accessories + Socks & Tights | 428 | 1.6 |
| Shoes + Socks & Tights | 326 | 1.5 |
| Accessories + Nightwear | 405 | 1.2 |

Most common pairs:

| pair | baskets with both | share of baskets | lift |
|---|---|---|---|
| Garment Lower body + Garment Upper body | 27,135 | 24.41% | 1.0 |
| Garment Full body + Garment Upper body | 13,665 | 12.29% | 0.9 |
| Garment Full body + Garment Lower body | 10,908 | 9.81% | 0.9 |
| Garment Upper body + Underwear | 7,615 | 6.85% | 0.9 |
| Accessories + Garment Upper body | 5,817 | 5.23% | 1.0 |
| Garment Lower body + Underwear | 5,706 | 5.13% | 0.9 |
| Garment Upper body + Swimwear | 4,646 | 4.18% | 0.6 |
| Garment Upper body + Shoes | 4,441 | 3.99% | 0.9 |

## Which first item goes with a larger basket

First line of the basket (file order, probably receipt order). By the first item's product group:

| first item's product group | baskets | 2+ articles | mean distinct articles | mean value |
|---|---|---|---|---|
| Swimwear | 8,838 | 82% | 4.06 | €48.0 |
| Socks & Tights | 1,061 | 79% | 3.62 | €38.7 |
| Underwear | 7,820 | 79% | 3.79 | €43.6 |
| Unknown | 384 | 73% | 3.29 | €46.3 |
| Garment Upper body | 41,420 | 71% | 3.60 | €50.2 |
| Garment Lower body | 26,259 | 70% | 3.40 | €50.7 |
| Accessories | 4,487 | 67% | 3.25 | €37.4 |
| Nightwear | 1,519 | 66% | 3.17 | €40.7 |
| Garment Full body | 15,361 | 63% | 3.22 | €51.6 |
| Shoes | 3,969 | 59% | 3.06 | €48.7 |

Departments of the first item (≥ 300 baskets; 76 departments), largest and smallest baskets:

| first item's department | baskets | 2+ articles | mean distinct articles | mean value |
|---|---|---|---|---|
| Shorts (Ladieswear) | 805 | 85% | 4.57 | €54.2 |
| Shorts (Divided) | 514 | 79% | 4.44 | €49.9 |
| Shorts & Skirts (Ladieswear) | 349 | 78% | 4.33 | €54.8 |
| Jersey Basic (Ladieswear) | 3,954 | 81% | 4.14 | €45.0 |
| Blouse (Ladieswear) | 2,955 | 77% | 4.09 | €51.4 |
| Swimwear (Ladieswear) | 8,370 | 83% | 4.08 | €48.1 |
| Jersey (Ladieswear) | 495 | 79% | 4.05 | €57.3 |
| Expressive Lingerie (Ladieswear) | 3,354 | 83% | 4.03 | €45.7 |
| Suit jacket (Ladieswear) | 951 | 54% | 2.68 | €53.2 |
| Campaigns (Ladieswear) | 854 | 54% | 2.57 | €42.8 |
| Heavy Basic Jersey (Menswear) | 466 | 59% | 2.51 | €32.7 |
| Outdoor/Blazers (Divided) | 1,048 | 46% | 2.49 | €52.2 |
| Boots (Ladieswear) | 756 | 48% | 2.47 | €49.7 |
| Outwear (Ladieswear) | 2,295 | 37% | 1.96 | €61.5 |

By the first item's price (quartiles), channel and age:

| first item | baskets | 2+ articles | mean distinct articles | mean value |
|---|---|---|---|---|
| price quarter 1 (€0–7) | 20,301 | 81% | 4.21 | €37.3 |
| price quarter 2 (€7–11) | 35,209 | 76% | 3.69 | €43.3 |
| price quarter 3 (€11–17) | 27,220 | 70% | 3.39 | €50.0 |
| price quarter 4 (€17–207) | 28,450 | 57% | 2.90 | €63.7 |
| new launch (first 4 weeks on sale) | 34,307 | 71% | 3.53 | €54.0 |
| established (8+ weeks on sale) | 47,341 | 72% | 3.58 | €45.7 |

## Predicting a multi-item basket (time-respecting)

P(2+ distinct articles), LightGBM trained on 45,670 baskets of 2019-03-01 .. 2019-12-31, tested on 41,322 from 2020. Base rate in the test: 71%.

| features | test ROC-AUC |
|---|---|
| first item (department, type, price, age, channel, day) | 0.651 |
| the customer's past baskets | 0.668 |
| both | 0.734 |

Customers with no earlier basket: 12% of test baskets. Among customers with 3+ earlier baskets, those whose past baskets averaged 2+ articles have 2+ articles now in 76% of baskets, the others in 49%.

