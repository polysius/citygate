# Results

<!-- Written by `uv run citygate results`. Do not edit by hand: change src/citygate/results.py. -->

`uv run citygate results` wrote every number here from one run of the decision cycle on seed 7 and three
what-if runs, each read back from the warehouse that run wrote. Each section says whether its numbers rest on
real data or on the seeded synthetic world. The numbers the source projects published are in
[docs/PROVENANCE.md](docs/PROVENANCE.md), not here.

To reproduce them, run these commands from the repo root:

```
uv sync
uv run citygate results
```

## The supply plan

Real demand, weather and prices, with synthetic capacity derates, program savings and contract terms.

The plan year runs from September 2026 to August 2027. The optimiser buys against 30 weather-year
demand scenarios. Total plan-year demand across them ranges from 192,798 to 243,983 MMcf, with a
mean of 218,657 MMcf.

| Strategy | Expected cost ($M), fitted years | Expected cost ($M), held-out years | Demand served, fitted years | Demand served, held-out years |
| --- | --- | --- | --- | --- |
| Optimised plan | 1,584.2 | 1,587.8 | 99.96% | 99.92% |
| Optimised plan, usual overhaul dates | 1,587.5 | 1,591.2 | 99.96% | 99.92% |
| Rule of thumb | 1,606.9 | 1,607.3 | 99.96% | 99.96% |

Fitted years are the weather years the plan was chosen on. That favours the optimised plan, so the
held-out columns are the fair test: each weather year is costed under commitments made without it.
The optimised plan costs $19.6M (1.2%) less than the rule of thumb on held-out weather years, and $22.7M less on the fitted years. It contracts peaking gas in January 2027 and February 2027.

## Maintenance schedule

Synthetic turbines and contract terms, with real prices and demand.

The plan chooses the month of each turbine overhaul that still has slack, inside a window that ends at the
usual date.

| Turbine | Window | Usual month | Chosen month |
| --- | --- | --- | --- |
| CS-C-2 | September 2026 to December 2026 | December 2026 | November 2026 |
| CS-C-4 | September 2026 to March 2027 | March 2027 | November 2026 |
| CS-N-1 | September 2026 to June 2027 | June 2027 | June 2027 |
| CS-N-3 | September 2026 to October 2026 | October 2026 | October 2026 |

The plan moves 2 of 4 overhauls off the usual month. Against the same plan with usual dates, choosing the months saves $3.2M in sample and $3.4M on held-out weather years.

## What-if runs

Each run changes one graph variable and reruns the whole decision cycle. Expected cost is on the fitted years.

| Variable | Expected cost ($M) | Change | What moved |
| --- | --- | --- | --- |
| None (baseline) | 1,584.2 | | |
| `storm_surge_m=3` | 1,595.1 | +10.8 | Peaking availability goes from 100% to 40% in January 2027, February 2027 and March 2027; peaking availability goes from 100% to 92% in April 2027; flooding takes out LNG-A in January 2027, February 2027, March 2027 and April 2027 |
| `uptake_scale=0` | 1,584.5 | +0.3 | The programs remove 0 MMcf instead of 43 MMcf; pipeline nominations rise by 9 MMcf |
| `temperature_shift_f=-3` | 1,772.5 | +188.2 | Mean plan-year demand before programs rises by 21,433 MMcf; pipeline nominations rise by 8,132 MMcf; the CS-C-2 overhaul moves from November 2026 to October 2026; the CS-C-4 overhaul moves from November 2026 to October 2026 |

## Forecasting

Real data: daily send-out is real monthly EIA deliveries spread over days by real Boston heating degree days.

The backtest has 6 rolling-origin folds. Each forecast sees only the weather known on the day it is made.
MASE is scaled by the seasonal naive forecast, so a value below 1 beats repeating last week. The score given
the actual weather of the target days is a diagnostic and plays no part in choosing the champion. The month
ahead error forecasts each calendar month whole and compares it with the published EIA total.

Models are tried from simplest to most complex. A more complex one takes over only when it lowers the mean
MASE by at least 5% and its 80% intervals cover at least 70% of backtest days.

| Model | MASE, 1 day | MASE, 7 days | MASE, 30 days | 80% interval coverage, 7 days | MASE given actual weather, 7 days (diagnostic) | Month-ahead error against EIA totals (MAPE) |
| --- | --- | --- | --- | --- | --- | --- |
| Seasonal naive | 1.034 | 1.034 | 1.643 | 0.799 | 1.034 | 25.8% |
| HDD regression (champion) | 0.870 | 0.870 | 0.870 | 0.734 | 0.392 | 18.4% |
| LightGBM, weather only | 0.868 | 0.868 | 0.868 | 0.799 | 0.346 | 16.9% |
| LightGBM, weather and lags | 0.834 | 0.844 | 0.856 | 0.794 | 0.327 | 15.8% |

The champion is HDD regression. Its MASE is below the seasonal naive forecast at every horizon. The population stability index of recent heating degree days against the same season in earlier years is 0.71, which is large by the usual bands.

## Turbine health

Synthetic: held-out run-to-failure units in the NASA C-MAPSS sensor layout.

| Model | RMSE (cycles) | NASA score |
| --- | --- | --- |
| Gradient boosting | 9.23 | 294.2 |
| Linear regression | 11.53 | 437.8 |

5 of 12 compressor units raise an anomaly alert at a 5% false-alarm rate. 4 are due for overhaul inside the plan year.

## Inspection search

Synthetic photos. Leave-one-out search on the labelled defect library:

| Embedder | Recall@1 | Mean average precision |
| --- | --- | --- |
| Handcrafted (default) | 0.975 | 0.590 |
| Raw pixels (baseline) | 0.212 | 0.216 |
| Colour histogram (baseline) | 0.613 | 0.328 |

The default embedder's classification matches the seeded truth on 22 of 22 asset photos. It finds 2 crack photos and 2 corrosion photos.

## Recommendations

Synthetic: 4,000 customers, 250 offers and 89,470 events. Metrics come from the test window.

| Model | Recall@10 | NDCG@10 | Catalogue coverage |
| --- | --- | --- | --- |
| Popularity | 0.2391 | 0.1375 | 0.156 |
| Recent popularity | 0.1638 | 0.0830 | 0.140 |
| Item-item CF | 0.2417 | 0.1339 | 0.896 |
| ALS | 0.2416 | 0.1297 | 0.448 |
| Two-stage ranker | 0.3061 | 0.1692 | 0.316 |

By NDCG@10 the best model is Two-stage ranker, 23% above popularity.

Uptake counts only the enrolments that showing an offer causes, measured against a holdout of 1 customer in
5 who is never shown one. Over the plan year the offers are expected to cause 16,651 extra
enrolments, scaled to Massachusetts customer counts. They remove 43 MMcf of residential demand.

## Revenue variance

Real data.

Revenue from September 2025 to August 2026 came in $383.6M above a normal-weather forecast. The variance splits into a weather effect of +$113.5M, a volume effect of -$299.2M, a mix effect of +$39.9M and a price effect of +$529.4M.

## Text-to-SQL agent

The agent has 29 benchmark questions with stored SQL. Offline, it answers a question only
when it means the same as one of them, and declines the rest. That is retrieval of known questions, not a
language model. This run measured no live-model accuracy.

## Brief

The baseline brief makes 145 claims, each with its SQL and value stored. 54
recompute their value from lower-level rows and 91 read back a stored row.
