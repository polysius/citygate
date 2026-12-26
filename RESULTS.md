# Results

<!-- Written by `uv run citygate results`. Do not edit by hand: change src/citygate/results.py. -->

`uv run citygate results` wrote every number here from one run of the decision cycle on seed 7 and five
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
demand scenarios. Total plan-year demand across them ranges from 192,549 to 243,638 MMcf, with a
mean of 218,429 MMcf.

Rebuilt for the plan years starting September 2015 to September 2025, each from the send-out and weather before it, the mean of the scenarios ran 5.2% above the actual monthly send-out on average, and 5.7% above it in December to February. Given each year's actual weather, the same models ran 0.4% above it, so most of the gap comes from the weather years replayed. The earliest of those plan years had only 26 weather years to replay. With the weather years of each rebuild moved along a temperature trend fitted to the weather years before that plan year, the mean ran 2.8% above the actual monthly send-out on average, and 3.8% above it in December to February. For this plan year, the straight line through the mean temperature of every complete weather year before it rises 0.57 F a decade. The trended figures rest on 11 rebuilt plan years, which limits how far they can be trusted.

| Strategy | Expected cost ($M), fitted years | Expected cost ($M), held-out years | Demand served, fitted years | Demand served, held-out years |
| --- | --- | --- | --- | --- |
| Optimised plan | 1,582.9 | 1,586.2 | 99.95% | 99.9% |
| Optimised plan, usual overhaul dates | 1,586.1 | 1,589.6 | 99.95% | 99.9% |
| Rule of thumb | 1,605.5 | 1,605.9 | 99.95% | 99.95% |

Fitted years are the weather years the plan was chosen on. That favours the optimised plan, so the
held-out columns are the fair test: each weather year is costed under commitments made without it.
The optimised plan costs $19.7M (1.2%) less than the rule of thumb on held-out weather years, and $22.6M less than it on the fitted years. It contracts peaking gas in January 2027 and February 2027.

### Planning for an average winter, and knowing the winter in advance

| Plan | Expected cost ($M), fitted years | Lowest single case served, fitted years |
| --- | --- | --- |
| Optimised plan | 1,582.9 | 97.96% |
| Plan for an average winter | 1,606.3 | 97.4% |
| Perfect weather foresight | 1,572.6 | cost only |

The plan for an average winter is fitted to the mean of the weather years' demand in each month, then costed on every year. The optimised plan is expected to cost $23.4M (1.5%) less than it (the value of the stochastic solution). The average-winter plan nominates 241,413 MMcf of pipeline gas over the year against 237,648, and contracts peaking in no months against 2. The optimised plan was chosen on these years, which favours it in this comparison.

Knowing each weather year before committing, with the storm surge still unknown, would save $10.3M a year of expected cost on the same years (the expected value of perfect information). No weather forecast could save this plan more, because none can say more about a year than its exact demand. The figure rests on these 30 years being the possible ones, on the assumed surge probabilities, and on a plan that already sees the whole year's demand when it adjusts storage and peaking.

## Maintenance schedule

Synthetic turbines and contract terms, with real prices and demand.

The plan chooses when to do each turbine overhaul that still has slack: inside one month of a window that ends
at the usual date, or on the usual dates.

| Turbine | Window | Usual date | Chosen month | On the usual dates |
| --- | --- | --- | --- | --- |
| CS-C-2 | September 2026 to December 2026 | 4 December 2026 | November 2026 | no |
| CS-C-4 | September 2026 to March 2027 | 8 March 2027 | November 2026 | no |
| CS-N-1 | September 2026 to June 2027 | 16 June 2027 | June 2027 | yes |
| CS-N-3 | September 2026 to October 2026 | 5 October 2026 | October 2026 | yes |

The plan moves 2 of 4 overhauls off the usual dates. Against the same plan with usual dates, choosing the months saves $3.2M in sample and $3.4M on held-out weather years. The saving is gross: the plan assumes enough crews for any number of overhauls in a month, and it charges nothing for bringing an overhaul forward, though the next one then comes sooner too.

## Flood risk

Real demand and weather, with a synthetic coast, assets and storm surge probabilities.

Weighing storm surges adds $0.40M to the expected cost of the optimised plan on the fitted years.

| Storm surge | Probability | Capacity lost | Lowest share of demand served in any weather year |
| --- | --- | --- | --- |
| No surge | 86% | none | 98.8% |
| 1 m surge | 10% | none | 98.8% |
| 2 m surge | 3% | 60% of peaking | 97.96% |
| 3 m surge | 1% | 60% of peaking | 97.96% |

The probabilities are assumptions of the twin, not measured. Unserved gas costs the filed penalty only, and repair costs and safety are left out, so on those counts the premium understates what flood risk costs. Until the storm month the plan adjusts in the same way whether or not the storm will come. It still sees each weather year's demand in advance, which could bias the premium either way. Figures per weather year are averages over the surge states, and the lowest of those averages for the optimised plan is 98.8%. The lowest single case serves 97.96% of demand, in weather year 2003 with either a 2 m surge or a 3 m surge. No commitment could serve more than 97.96% in the worst case, which the optimised plan reaches, and reaching 98% needs 85 MMcf more gas in the months that run short; in that case pipeline, storage withdrawal and peaking are all at their limits, and more of any of them would serve more.

Flood risk changed none of the optimised plan's commitments: its pipeline nominations, peaking contracts and overhaul timing are those of the plan fitted with no storm possible.

### Protecting sites from flood

The site most worth protecting is LNG-A: up to $0.40M a year to the plan, and with it protected the worst case meets the 98% target. Each row re-solves the optimised plan with that protection. The saving is the most a year of protection is worth to the plan. It holds under the surge probabilities above, which are assumptions of the twin. Unserved gas costs the filed penalty only, and repair costs and safety are left out, so on those counts the saving understates what protection is worth. The plan also sees each weather year's demand in advance, which could bias it either way. Protecting a site need not lift the worst case when another resource binds.

| Site protected | Feeds | Expected plan cost saved a year ($M) | Lowest single case served | Meets the 98% target |
| --- | --- | --- | --- | --- |
| LNG-A | peaking | 0.40 | 98.8% | yes |
| every site | | 0.40 | 98.8% | yes |

## What-if runs

Each run changes one graph variable and reruns the whole decision cycle. Expected cost is of the fitted plan on the
baseline's weather years, so that a run fitted to a different window or to trended years is compared on the same
years.

| Variable | Expected cost ($M) | Change | What moved |
| --- | --- | --- | --- |
| None (baseline) | 1,582.9 | | |
| `storm_surge_m=3` | 1,593.1 | +10.2 | Peaking availability goes from 100% to 40% in January 2027, February 2027 and March 2027; peaking availability goes from 100% to 92% in April 2027; flooding takes out LNG-A in January 2027, February 2027, March 2027 and April 2027 |
| `uptake_scale=0` | 1,583.2 | +0.3 | The programs remove 0 MMcf instead of 35 MMcf; pipeline nominations rise by 35 MMcf |
| `temperature_shift_f=-3` | 1,770.4 | +187.5 | Mean plan-year demand before programs rises by 21,330 MMcf; pipeline nominations rise by 7,899 MMcf; the CS-C-2 overhaul moves from November 2026 to October 2026; the CS-C-4 overhaul moves from November 2026 to October 2026 |
| `weather_year_count=15` | 1,583.2 | +0.3 | Mean plan-year demand before programs falls by 3,940 MMcf; pipeline nominations fall by 1,173 MMcf |
| `trend_weather_years=True` | 1,583.5 | +0.6 | Mean plan-year demand before programs falls by 5,899 MMcf; pipeline nominations fall by 1,759 MMcf |

### The weather window

| Weather years fitted | Expected cost ($M) | Lowest single case served |
| --- | --- | --- |
| 30 (baseline) | 1,582.9 | 97.96% |
| 15 | 1,583.2 | 97.96% |
| 30, trended | 1,583.5 | 97.96% |

Each plan's commitments are costed on the same 30 weather years, those of the baseline. The baseline was fitted to all of them, which favours it on cost. Those years are as recorded, not trended, which favours the baseline over a trended plan.

| Weather years replayed | Expected cost ($M), held-out years | Lowest single case served, fitted years | Scenario mean against actual months |
| --- | --- | --- | --- |
| 30 (baseline) | 1,586.2 | 97.96% | +5.2% |
| 15 | 1,555.7 | 99.5% | +3.8% |
| 30, trended | 1,539.6 | 98.4% | +2.8% |

Here the rows are judged on different years, each on its own, so their costs and worst cases are not comparable. Within a row the cost is on held-out years and the lowest case is on the fitted years, so the two columns are not on one basis. They say what each plan expects. The window trades warm bias against the cold the plan prepares for. In the backtest, moving the weather years along the trend takes the scenario mean against actual months from +5.2% to +2.8% with 30 years and from +3.8% to +2.6% with 15 years. The 15-year window leaves out weather year 2003, where the baseline's lowest single case falls.

## Forecasting

Real data: daily send-out is real monthly EIA deliveries spread over days by real Boston heating degree days.

The backtest has 6 rolling-origin folds. Each forecast sees send-out only through the last month end on or
before the day it is made, and weather known up to that day. MASE divides each error by the error, on the training
data, of repeating the value of one week before. The seasonal naive forecast repeats the latest known week, which
can be weeks old, so compare a model with its row rather than with 1. The score given the actual weather of the
target days is a diagnostic and plays no part in choosing the champion. The month ahead error forecasts each
calendar month whole from the day before it starts, with the model refitted every third month, and compares it
with the published EIA total.

Models are tried from simplest to most complex. A more complex one takes over only when it lowers the mean
MASE by at least 5% and its 80% intervals cover at least 70% of backtest days.

| Model | MASE, 1 day | MASE, 7 days | MASE, 30 days | 80% interval coverage, 7 days | MASE given actual weather, 7 days (diagnostic) | Month-ahead error against EIA totals (MAPE) | Month-ahead bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Seasonal naive | 1.388 | 1.541 | 2.244 | 0.784 | 1.541 | 25.8% | +3.3% |
| HDD regression (champion) | 0.914 | 0.914 | 0.914 | 0.731 | 0.412 | 10.7% | +4.0% |
| LightGBM, weather only | 0.915 | 0.915 | 0.915 | 0.799 | 0.363 | 13.0% | +8.6% |
| LightGBM, weather and lags | 0.902 | 0.899 | 0.900 | 0.796 | 0.353 | 11.0% | +7.6% |

The champion is HDD regression. Its MASE is below the seasonal naive forecast at every horizon. On average the month-ahead forecasts run high for Seasonal naive (by 3.3%), HDD regression (by 4.0%), LightGBM, weather only (by 8.6%) and LightGBM, weather and lags (by 7.6%). The population stability index of the latest complete heating season's degree days (October to April) against earlier heating seasons is 0.04, which is small by the usual bands.

## Turbine health

Synthetic: held-out run-to-failure units in the NASA C-MAPSS sensor layout.

| Model | RMSE (cycles) | NASA score |
| --- | --- | --- |
| Gradient boosting | 9.23 | 294.2 |
| Linear regression | 11.53 | 437.8 |

5 of 12 compressor units raise an anomaly alert at a 5% false-alarm rate. 4 are due for overhaul inside the plan year.

What each model's errors cost the supply plan. Each row plans on that model's remaining lives and costs the commitments on the true ones, with the inspection findings at the truth in both.

| Model | RMSE (cycles) | Expected cost on true capacity ($M), fitted years | Added cost against the truth ($M) | Lowest single case served on true capacity |
| --- | --- | --- | --- | --- |
| Gradient boosting | 9.23 | 1,582.90 | +0.00 | 97.96% |
| Linear regression | 11.53 | 1,593.33 | +10.42 | 97.96% |
| The truth | | 1,582.90 | +0.00 | 97.96% |

On the fitted years, the added cost against the truth is +$0.00M for Gradient boosting and +$10.42M for Linear regression.

On true capacity the committed nominations and peaking contracts stay, and gas nominated above what the pipeline can carry is paid for and not received. A chosen overhaul month stays, starting on its first day or on the usual date if the plan kept that, and a unit that reaches its true end of life first is out from then until the overhaul ends. A unit with no overhaul committed is out for 21 days from its true end of life, so a missed failure carries no extra cost for coming unplanned.

## Inspection search

Synthetic photos. Leave-one-out search on the labelled defect library:

| Embedder | Recall@1 | Mean average precision |
| --- | --- | --- |
| Handcrafted (default) | 0.975 | 0.590 |
| Raw pixels (baseline) | 0.212 | 0.216 |
| Colour histogram (baseline) | 0.613 | 0.328 |

The default embedder's classification matches the seeded truth on 22 of 22 asset photos. It finds 2 crack photos and 2 corrosion photos.

What each embedder's errors cost the supply plan. Each row plans on that embedder's findings and costs the commitments on the true defects, with the turbines' remaining lives at the truth in both.

| Model | Recall@1 | Expected cost on true capacity ($M), fitted years | Added cost against the truth ($M) | Lowest single case served on true capacity |
| --- | --- | --- | --- | --- |
| Handcrafted (default) | 0.975 | 1,582.90 | +0.00 | 97.96% |
| Raw pixels (baseline) | 0.212 | 1,582.90 | +0.00 | 97.96% |
| Colour histogram (baseline) | 0.613 | 1,582.91 | +0.01 | 97.96% |
| The truth | | 1,582.90 | +0.00 | 97.96% |

The default embedder matches the truth on all 22 asset photos, so its added cost is zero, against +$0.00M for Raw pixels (baseline) and +$0.01M for Colour histogram (baseline). Every repair starts with the plan year and lasts at most 30 days, so these costs show only what a wrong finding does in September 2026, when the run's plan nominates 9,750 of the 28,438 MMcf the pipeline can carry.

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
5 who is never shown one. Over the plan year the offers are expected to cause 13,836 extra
enrolments, scaled to Massachusetts customer counts. They remove 35 MMcf of residential demand.

Showing each offered customer their top 3 offers is estimated to cause 1.07% incremental enrolment (enrolments per offered customer). The simulator's own probabilities put it at 1.53%, so the estimate is 30% below it. The estimate subtracts the holdout's own enrolment rate, which rests on 21 enrolments; counting noise in those alone moves the estimate by about 14% (one standard error).

### How big should the holdout be?

Holding out 1 in 2 customers instead of 1 in 5 would move the uptake estimate's relative standard error from 17% to 16%, and forgo 22.0 MMcf of demand reduction a year instead of 8.8. The most at stake, $0.17M a year, compares with the plan's expected cost of $1,582.9M.

| Holdout | Holdout customers | Relative standard error | Forgone reduction (MMcf a year) | Value ($M a year) |
| --- | --- | --- | --- | --- |
| 1 in 2 | 1,798 | 16% | 22.0 | 0.17 |
| 1 in 5 (current) | 719 | 17% | 8.8 | 0.07 |
| 1 in 10 | 360 | 22% | 4.4 | 0.03 |
| 1 in 20 | 180 | 29% | 2.2 | 0.02 |

Value prices the forgone gas at $7,920 per MMcf, a linear approximation from two runs, with and without programs. Customers and error are for the 3,595 residential customers measured here, while the forgone gas is for all of Massachusetts; the rates are this run's own noisy estimates, and the binomial error leaves out how far the estimate moves from seed to seed. The error falls with the square root of the customers measured, so a utility measuring on all its residential customers would see a far smaller error at every size and could hold out a far smaller share. The error at 1 in 5 is larger than the counting noise quoted above because it also counts the noise in the offered customers' own rate.

## Revenue variance

Real data.

Revenue from September 2025 to August 2026 came in $383.6M above a normal-weather forecast. The variance splits into a weather effect of +$113.5M, a volume effect of -$299.2M, a mix effect of +$39.9M and a price effect of +$529.4M.

## Text-to-SQL agent

The agent has 35 benchmark questions with stored SQL. Offline, it answers a question only
when it means the same as one of them, and declines the rest. That is retrieval of known questions, not a
language model. This run measured no live-model accuracy.

## Brief

The baseline brief makes 173 claims, each with its SQL and value stored. 93
recompute their value from lower-level rows and 80 read back a stored row.
