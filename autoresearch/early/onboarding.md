# E32: new-brand onboarding (E18a recipe, seed 0, windows [1, 3, 5, 6])

Score on the brand's departments (mean units captured, days 1-3) when the model has seen the brand's last k weeks of launches and sales. The outcome is weeks 2-8, so a brand's launches only become labelled training examples after 8 weeks: k = 4 adds sales history only; k = 12 and 26 add about 4 and 18 weeks of labelled launches.

| brand (index group) | naive | k = 0 (never sold) | 4 weeks | 12 weeks | 26 weeks | full history | share of the seen-vs-unseen gap closed at 26 weeks |
|---|---|---|---|---|---|---|---|
| Ladieswear | 0.523 | 0.569 | 0.576 | 0.608 | 0.619 | 0.658 | 56% |
| Divided | 0.464 | 0.506 | 0.508 | 0.537 | 0.532 | 0.557 | 51% |
| Menswear | 0.552 | 0.500 | 0.522 | 0.544 | 0.591 | 0.682 | 50% |
