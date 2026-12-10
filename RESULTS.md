# Results

Every number here comes from one run of `citygate demo` on seed 7, then three what-if runs with
`citygate run --set`. Each section says whether the number rests on real data or on the seeded
synthetic world. The numbers the source projects published are in [docs/PROVENANCE.md](docs/PROVENANCE.md),
not here.

To reproduce them, run these commands from the repo root:

```
uv sync
uv run citygate demo
uv run citygate run --set storm_surge_m=3
uv run citygate run --set uptake_scale=0
uv run citygate run --set temperature_shift_f=-3
```

## The supply plan

The plan year runs from September 2026 to August 2027, the twelve months after the last published EIA
month. The optimiser buys against 30 weather-year demand scenarios. Total plan-year demand across them
ranges from 192,798 to 243,983 MMcf, with a mean of 218,657 MMcf.

| Strategy | Expected cost ($M) | Expected share of demand served |
|---|---|---|
| Optimised plan | 1,569.2 | 99.95% |
| Rule of thumb | 1,593.4 | 99.96% |

The optimised plan costs $24.2M (1.5%) less than the rule of thumb on the same scenarios. It contracts
peaking gas in January and February only. Demand, weather and prices are real or derived from real data.
Capacity derates, program savings and contract terms come from the synthetic world.

## What-if runs

Each run changes one graph variable and reruns the whole decision cycle.

| Variable | Expected cost ($M) | Change | What moved |
|---|---|---|---|
| None (baseline) | 1,569.2 | | |
| `storm_surge_m=3` | 1,578.2 | +9.0 | A 3 m surge floods the estuary LNG plant, so January peaking availability falls to 40% |
| `uptake_scale=0` | 1,573.4 | +4.2 | The efficiency programs no longer remove 493 MMcf of residential demand |
| `temperature_shift_f=-3` | 1,768.1 | +198.9 | Every weather year runs 3F colder |

## Forecasting (real data)

The forecasters predict daily send-out, which is real monthly EIA deliveries spread over days by real Boston
heating degree days. The backtest has six rolling-origin folds over the last three years. MASE is scaled by
the seasonal naive forecast, so a value below 1 beats repeating last week.

| Model | MASE, 1 day | MASE, 7 days | MASE, 30 days | 80% interval coverage, 7 days |
|---|---|---|---|---|
| Seasonal naive | 1.034 | 1.034 | 1.643 | 0.799 |
| HDD regression | 0.392 | 0.392 | 0.392 | 0.739 |
| LightGBM, weather only | 0.346 | 0.346 | 0.346 | 0.606 |
| LightGBM, weather and lags (champion) | 0.320 | 0.324 | 0.331 | 0.752 |

The population stability index of the last 90 days against the same season in earlier years is 0.71.
Summer 2026 had no heating degree days, while about 17% of the same days in earlier years had some.

A scenario backtest built the 2024-25 gas year from data before September 2024. All 12 actual months fell
inside the scenario range, and the winter means were within 6% of the actuals.

## Turbine health (synthetic)

These figures cover held-out run-to-failure units in the NASA C-MAPSS sensor layout. The RUL target is capped
at 125 cycles.

| Model | RMSE (cycles) | NASA score |
|---|---|---|
| Gradient boosting | 9.23 | 294.2 |
| Linear regression | 11.53 | 437.8 |

Five of the 12 compressor units raise an anomaly alert at a 5% false-alarm rate. Three units are due for
overhaul inside the plan year.

## Inspection search (synthetic)

Leave-one-out search on the labelled defect library (40 photos for each of 6 classes):

| Embedder | Recall@1 | Mean average precision |
|---|---|---|
| Handcrafted (default) | 0.975 | 0.590 |
| Raw pixels | 0.212 | 0.216 |

On the 22 asset photos, search finds 2 cracks and 2 cases of corrosion, which matches the seeded truth.

## Recommendations (synthetic)

These figures come from the test window of 4,000 sampled customers, 250 offers and 114,105 events.

| Model | Recall@10 | NDCG@10 | Catalogue coverage |
|---|---|---|---|
| Popularity | 0.2302 | 0.1336 | 0.152 |
| Recent popularity | 0.1553 | 0.0791 | 0.148 |
| Item-item CF | 0.2462 | 0.1387 | 0.908 |
| ALS | 0.2246 | 0.1242 | 0.452 |
| Two-stage ranker | 0.2861 | 0.1689 | 0.320 |

The ranker's lift over popularity depends on the seed. Earlier seeds gave between 11% and 26%. The plan
year's expected enrolments, scaled to Massachusetts customer counts, are about 120,000. They remove 493 MMcf
of residential demand.

## Revenue variance (real data)

Revenue for September 2025 to August 2026 came in $383.6M above a normal-weather forecast. The variance
splits into a weather effect of +$113.5M, a volume effect of -$299.2M, a mix effect of +$39.9M and a price
effect of +$529.4M. The four effects sum exactly to the variance.

## Text-to-SQL agent

- Offline, the agent answers its 28 benchmark questions with execution accuracy 1.0, because it returns
  their stored SQL. This is a retrieval of known questions, not a language model.
- The guard rejects 76 attack strings, including DuckDB file readers, and the agent stops 24 prompt attacks.
- No live-model accuracy has been measured in this repo.

## Brief

The baseline brief makes 120 claims. Each claim links to an evidence entry: an artifact row with a query
that reproduces it, or a page of a filed document.
