# E96: the model's day-2 call vs H&M's rollout call (E90 product-and-customer model, full H&M, 7 windows)

The rollout call uses up to 20 days of sales; the model uses 2. Means over 7 windows.

| comparison | outcome | flag | flagged / window | precision (best sellers) | recall | winner units captured |
|---|---|---|---|---|---|---|
| (a) all launches | all channels | H&M rollout | 485 | 0.165 | 0.276 | 0.355 |
| (a) all launches | all channels | model day-2 top 15% | 500 | 0.231 | 0.379 | 0.455 |
| (a) all launches | all channels | both | 107 | 0.299 | 0.111 | 0.173 |
| (a) all launches | all channels | rollout OR model | 877 | 0.186 | 0.543 | 0.636 |
| (b) online-only launches, matched | all channels | H&M rollout | 485 | 0.183 | 0.461 | 0.597 |
| (b) online-only launches, matched | all channels | model day-2, same count | 485 | 0.183 | 0.434 | 0.692 |
| (a) all launches | online units only | H&M rollout | 485 | 0.145 | 0.248 | 0.362 |
| (a) all launches | online units only | model day-2 top 15% | 500 | 0.206 | 0.337 | 0.416 |
| (a) all launches | online units only | both | 107 | 0.277 | 0.104 | 0.166 |
| (a) all launches | online units only | rollout OR model | 877 | 0.164 | 0.481 | 0.611 |
| (b) online-only launches, matched | online units only | H&M rollout | 485 | 0.129 | 0.327 | 0.502 |
| (b) online-only launches, matched | online units only | model day-2, same count | 485 | 0.177 | 0.422 | 0.674 |

- Overlap (a) all channels: 22% of rolled-out launches are also in the model's flag.
- Overlap (b) all channels: 44% of rolled-out launches are also in the model's flag.
- Overlap (a) online units only: 22% of rolled-out launches are also in the model's flag.
- Overlap (b) online units only: 44% of rolled-out launches are also in the model's flag.
