# C84: basket structure, H&M (all channels)

31,788,324 lines in 9,080,179 baskets (customer × day). Lines per basket: mean 3.50, median 2; distinct articles: mean 3.15. Basket value: mean €39.8, median €24.9 (1 price unit = 4,700 NOK, 11.5 NOK/EUR). 67% of baskets hold 2+ distinct articles and carry 87% of the value.

- online: 60% of baskets, mean 4.11 lines, €50.1, 71% with 2+ articles
- store: 40% of baskets, mean 2.59 lines, €24.4, 61% with 2+ articles

## Items per basket

| lines | share of baskets | share of value | mean value | distinct articles |
|---|---|---|---|---|
| 1 | 29.6% | 10.2% | €13.7 | 1.00 |
| 2 | 23.4% | 13.8% | €23.6 | 1.89 |
| 3 | 14.4% | 12.0% | €33.0 | 2.83 |
| 4–5 | 15.8% | 19.1% | €48.2 | 4.02 |
| 6–10 | 12.3% | 25.5% | €82.1 | 6.48 |
| 11+ | 4.5% | 19.4% | €173.3 | 12.69 |

## Department pairs

Of the baskets with 2+ distinct articles, 85% span two or more departments (mean 3.01 departments).

Pairs with at least 908 baskets: 4,477. Highest lift:

| pair | baskets with both | lift |
|---|---|---|
| Blazer (Menswear) #5131 + Trouser (Menswear) #5631 | 1,463 | 460.9 |
| Men Sport Bottoms (Sport) + Men Sport Woven (Sport) | 2,070 | 285.5 |
| Baby Boy Knitwear (Baby/Children) + Baby Boy Woven (Baby/Children) | 2,144 | 251.3 |
| Blazer S&T (Menswear) + Trouser S&T (Menswear) | 4,584 | 249.0 |
| Kids Boy Trouser (Baby/Children) + Kids Boy Shirt (Baby/Children) | 1,658 | 242.3 |
| Baby Girl Knitwear (Baby/Children) + Baby Girl Woven (Baby/Children) | 1,669 | 216.6 |
| Baby Girl Jersey Fancy (Baby/Children) + Baby Girl Knitwear (Baby/Children) | 1,951 | 208.9 |
| Baby Girl Jersey Fancy (Baby/Children) + Baby Girl Woven (Baby/Children) | 3,363 | 204.5 |
| Kids Girl Trouser (Baby/Children) + Kids Girl Jersey Basic (Baby/Children) | 938 | 196.0 |
| Baby Boy Jersey Fancy (Baby/Children) + Baby Boy Woven (Baby/Children) | 5,000 | 193.1 |
| Young Boy Trouser (Baby/Children) + Young Boy Shirt (Baby/Children) | 1,742 | 192.9 |
| Kids Boy Trouser (Baby/Children) + Kids Boy Knitwear (Baby/Children) | 1,002 | 192.3 |

Most common pairs:

| pair | baskets with both | share of baskets | lift |
|---|---|---|---|
| Basic 1 (Divided) + Jersey Basic (Ladieswear) | 146,798 | 1.62% | 2.1 |
| Jersey fancy (Ladieswear) + Jersey Basic (Ladieswear) | 145,899 | 1.61% | 1.8 |
| Ladies Sport Bottoms (Sport) + Ladies Sport Bras (Sport) | 139,563 | 1.54% | 11.2 |
| Blouse (Ladieswear) #1522 + Jersey fancy (Ladieswear) | 126,776 | 1.40% | 2.2 |
| Jersey fancy (Ladieswear) + Trouser (Ladieswear) #1722 | 121,661 | 1.34% | 1.7 |
| Casual Lingerie (Ladieswear) + Expressive Lingerie (Ladieswear) | 117,547 | 1.29% | 4.9 |
| Blouse (Ladieswear) #1522 + Trouser (Ladieswear) #1722 | 106,783 | 1.18% | 1.9 |
| Jersey Basic (Ladieswear) + Trouser (Ladieswear) #1722 | 101,595 | 1.12% | 1.3 |

## Product-group pairs

Of the baskets with 2+ distinct articles, 67% span two or more product groups.

Pairs with at least 908 baskets: 53. Highest lift:

| pair | baskets with both | lift |
|---|---|---|
| Underwear + Unknown | 35,142 | 3.3 |
| Accessories + Items | 1,615 | 2.6 |
| Accessories + Bags | 2,183 | 2.6 |
| Nightwear + Underwear | 70,013 | 2.0 |
| Socks & Tights + Unknown | 6,407 | 1.7 |
| Nightwear + Socks & Tights | 20,315 | 1.7 |
| Socks & Tights + Underwear | 98,552 | 1.6 |
| Nightwear + Unknown | 3,299 | 1.6 |
| Accessories + Socks & Tights | 77,862 | 1.5 |
| Accessories + Shoes | 85,456 | 1.3 |

Most common pairs:

| pair | baskets with both | share of baskets | lift |
|---|---|---|---|
| Garment Lower body + Garment Upper body | 2,058,707 | 22.67% | 1.0 |
| Garment Full body + Garment Upper body | 936,818 | 10.32% | 0.8 |
| Garment Full body + Garment Lower body | 705,426 | 7.77% | 0.9 |
| Garment Upper body + Underwear | 585,874 | 6.45% | 0.8 |
| Accessories + Garment Upper body | 565,139 | 6.22% | 0.9 |
| Garment Lower body + Underwear | 412,738 | 4.55% | 0.8 |
| Accessories + Garment Lower body | 358,751 | 3.95% | 0.8 |
| Garment Upper body + Swimwear | 303,173 | 3.34% | 0.6 |

## Which first item goes with a larger basket

First line of the basket (file order, probably receipt order). By the first item's product group:

| first item's product group | baskets | 2+ articles | mean distinct articles | mean value |
|---|---|---|---|---|
| Swimwear | 563,106 | 81% | 3.86 | €43.2 |
| Underwear | 705,155 | 74% | 3.31 | €34.6 |
| Socks & Tights | 195,685 | 74% | 3.06 | €25.4 |
| Unknown | 25,923 | 70% | 3.08 | €38.5 |
| Garment Upper body | 3,639,497 | 67% | 3.15 | €39.7 |
| Garment Lower body | 1,985,500 | 67% | 3.14 | €43.6 |
| Nightwear | 110,754 | 63% | 2.85 | €33.8 |
| Accessories | 562,772 | 62% | 2.72 | €25.8 |
| Garment Full body | 1,041,700 | 61% | 3.00 | €44.9 |
| Items | 2,336 | 58% | 2.23 | €16.9 |
| Shoes | 243,900 | 57% | 2.84 | €43.4 |
| Bags | 2,976 | 39% | 2.02 | €27.0 |

Departments of the first item (≥ 908 baskets; 245 departments), largest and smallest baskets:

| first item's department | baskets | 2+ articles | mean distinct articles | mean value |
|---|---|---|---|---|
| Kids Girl Jersey Basic (Baby/Children) | 4,361 | 85% | 4.98 | €35.8 |
| Kids Boy Jersey Basic (Baby/Children) | 4,434 | 85% | 4.79 | €39.9 |
| Young Boy Shorts (Baby/Children) | 1,780 | 86% | 4.74 | €44.1 |
| Kids Boy Shorts (Baby/Children) | 1,044 | 84% | 4.38 | €33.9 |
| Jersey inactive from s1 (Menswear) | 2,647 | 80% | 4.33 | €48.4 |
| Kids Girl Knitwear (Baby/Children) | 4,973 | 79% | 4.21 | €36.2 |
| Kids Girl S&T (Baby/Children) | 2,477 | 80% | 4.21 | €35.2 |
| Nursing (Ladieswear) | 1,059 | 83% | 4.19 | €57.8 |
| Jacket Street (Menswear) | 4,737 | 41% | 2.10 | €41.0 |
| Outwear (Ladieswear) #1201 | 157,755 | 38% | 1.99 | €57.4 |
| Jacket Smart (Menswear) | 6,668 | 39% | 1.99 | €59.0 |
| EQ & Special Collections (Ladieswear) #3439 | 2,553 | 41% | 1.93 | €17.6 |
| Outwear & Blazers (Ladieswear) | 4,507 | 36% | 1.92 | €77.8 |
| Jacket (Menswear) | 925 | 32% | 1.85 | €102.1 |

By the first item's price (quartiles), channel and age:

| first item | baskets | 2+ articles | mean distinct articles | mean value |
|---|---|---|---|---|
| price quarter 1 (€0–7) | 2,178,486 | 75% | 3.45 | €27.2 |
| price quarter 2 (€7–10) | 1,971,771 | 72% | 3.31 | €34.6 |
| price quarter 3 (€10–14) | 1,740,619 | 69% | 3.18 | €39.7 |
| price quarter 4 (€14–242) | 3,189,303 | 59% | 2.82 | €51.7 |
| online basket | 5,445,901 | 71% | 3.58 | €50.1 |
| store basket | 3,634,278 | 61% | 2.49 | €24.4 |
| new launch (first 4 weeks on sale) | 1,402,284 | 68% | 3.22 | €48.2 |
| established (8+ weeks on sale) | 5,141,542 | 68% | 3.18 | €36.8 |

## Predicting a multi-item basket (time-respecting)

P(2+ distinct articles), LightGBM trained on 600,000 baskets of 2019-03-01 .. 2019-12-31, tested on 600,000 from 2020. Base rate in the test: 69%.

| features | test ROC-AUC |
|---|---|
| first item (department, type, price, age, channel, day) | 0.679 |
| the customer's past baskets | 0.652 |
| both | 0.731 |

Customers with no earlier basket: 8% of test baskets. Among customers with 3+ earlier baskets, those whose past baskets averaged 2+ articles have 2+ articles now in 73% of baskets, the others in 52%.

