# Results

<!-- Written by `uv run citygate results`. Do not edit by hand: change src/citygate/results/. -->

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

Rebuilt for the plan years starting September 2015 to September 2025, each from the send-out and weather before it, the mean of the scenarios ran 5.2% above the actual monthly send-out on average, and 5.7% above it in December to February. Given each year's actual weather, the same models ran 0.4% above it, so most of the gap comes from the weather years replayed. The earliest of those plan years had only 26 weather years to replay. With the weather years of each rebuild moved along a temperature trend fitted to the weather years before that plan year, the mean ran 2.8% above the actual monthly send-out on average, and 3.8% above it in December to February. For this plan year, the straight line through the mean temperature of every complete weather year before it rises 0.57 F a decade. Both sets of figures rest on the same 11 rebuilt plan years. The trend was tried because of the bias as recorded, on those years, so they do not test it out of sample.

| Strategy | Expected cost ($M), fitted years | Expected cost ($M), held-out years | Demand served, fitted years | Demand served, held-out years |
| --- | --- | --- | --- | --- |
| Optimised plan | 1,582.9 | 1,586.1 | 99.95% | 99.9% |
| Optimised plan, usual overhaul dates | 1,586.1 | 1,589.5 | 99.95% | 99.9% |
| Rule of thumb | 1,605.4 | 1,605.8 | 99.95% | 99.95% |

Fitted years are the weather years the plan was chosen on. That favours the optimised plan, so the
held-out columns are the fair test: each weather year is costed under commitments made without it.
The optimised plan costs $19.7M (1.2%) less than the rule of thumb on held-out weather years, and $22.6M less than it on the fitted years. It contracts peaking gas in January 2027 and February 2027.

### Planning for an average winter, and knowing the winter in advance

| Plan | Expected cost ($M), fitted years | Lowest single case served, fitted years |
| --- | --- | --- |
| Optimised plan | 1,582.9 | 97.96% |
| Plan for an average winter | 1,606.3 | 97.4% |
| Perfect weather foresight | 1,572.5 | cost only |

The plan for an average winter is fitted to the mean of the weather years' demand in each month, then costed on every year. The optimised plan is expected to cost $23.4M (1.5%) less than it (the value of the stochastic solution). The average-winter plan nominates 241,412 MMcf of pipeline gas over the year against 237,642, and contracts peaking in no months against 2. The optimised plan was chosen on these years, which favours it in this comparison.

Knowing each weather year before committing, with the storm surge still unknown, would save $10.3M a year of expected cost on the same years (the expected value of perfect information), and $13.6M against the optimised plan's cost on held-out years. Only within the model do these figures bound what knowing the weather better is worth. They take these 30 years, and the demand the scenarios give them, as the possible ones, though the scenarios run above actual send-out. They rest on the assumed surge probabilities. And the plan already sees the whole year's demand when it adjusts storage and peaking, so they leave out what a forecast is worth to those adjustments.

These two figures come from one sample of weather years. Drawing that many years from it again with replacement, 200 times, and solving the plans on each draw, 90% of the draws put the value of the stochastic solution between $12.0M and $36.7M (estimate $23.4M) and the expected value of perfect information between $6.6M and $12.4M (estimate $10.3M). This spread covers which years of the same climate were sampled. It does not cover a changing climate or errors in the model. Treat the ranges as rough, because each draw repeats some years and leaves others out.

The solver closed the fits of both plans to within 0.0001% of their optimum.

## What moves the plan

Real demand, weather and prices, with synthetic contract terms, operating limits, capacity derates, program
savings and surge probabilities.

Each input is moved 10% down and 10% up, the others held, and the optimised plan is fitted again. A cost is that of the plan made knowing the moved value, not the cost of having been wrong about it. The unmoved plan costs $1,582.9M on the fitted years and serves 97.96% in its lowest single case. A 10% move is a probe of each input, not an estimate of how uncertain it is.

| Input | Data | Cost at -10% ($M), fitted years | Cost at +10% ($M), fitted years | Lowest single case served at -10% | Lowest single case served at +10% | Commitments changed |
| --- | --- | --- | --- | --- | --- | --- |
| Demand level | real | 1,421.2 | 1,813.6 | 99.5% | 96.2% | -10%: peaking dropped in January 2027 and February 2027, CS-C-4 overhaul, nominations in 4 months; +10%: CS-C-2 overhaul, CS-C-4 overhaul, nominations in 2 months |
| Citygate price level | real | 1,426.1 | 1,739.6 | 97.96% | 97.96% | none |
| Pipeline take-or-pay share | synthetic | 1,551.6 | 1,615.6 | 97.96% | 97.96% | -10%: nominations in 6 months; +10%: nominations in 8 months |
| Storage capacity | synthetic | 1,614.7 | 1,553.9 | 97.5% | 98.4% | -10%: nominations in 2 months; +10%: peaking dropped in February 2027, nominations in 2 months |
| Pipeline capacity | synthetic | 1,607.8 | 1,604.3 | 96.5% | 99.4% | -10%: CS-C-2 overhaul, CS-C-4 overhaul, nominations in 12 months; +10%: peaking dropped in February 2027, CS-C-4 overhaul, nominations in 11 months |
| Storage fill at the start | synthetic | 1,599.4 | 1,567.0 | 97.96% | 97.96% | -10%: nominations in 1 month; +10%: nominations in 1 month |
| Surplus resale share | synthetic | 1,593.2 | 1,571.9 | 97.96% | 97.96% | -10%: nominations in 2 months; +10%: nominations in 1 month |
| Storage withdrawal limit | synthetic | 1,589.6 | 1,578.8 | 97.5% | 98.4% | +10%: peaking dropped in February 2027 |
| Storage injection limit | synthetic | 1,584.2 | 1,581.9 | 97.96% | 97.96% | -10%: nominations in 2 months; +10%: nominations in 2 months |
| Peaking capacity | synthetic | 1,584.0 | 1,581.9 | 97.9% | 98.0% | none |
| Peaking price multiple | synthetic | 1,582.1 | 1,583.6 | 97.96% | 97.96% | none |
| Unserved demand penalty | synthetic | 1,582.2 | 1,583.5 | 97.96% | 97.96% | none |
| Peaking standby fee | synthetic | 1,582.5 | 1,583.3 | 97.96% | 97.96% | none |
| Storage injection fee | synthetic | 1,582.5 | 1,583.2 | 97.96% | 97.96% | none |
| Storage withdrawal fee | synthetic | 1,582.7 | 1,583.0 | 97.96% | 97.96% | none |
| Storm surge probabilities | synthetic | 1,582.8 | 1,582.9 | 97.96% | 97.96% | none |
| Efficiency program savings | synthetic | 1,582.9 | 1,582.8 | 97.96% | 97.96% | none |

Cost moves most with demand level (real, -$161.6M at -10% and +$230.7M at +10%) and citygate price level (real, -$156.8M at -10% and +$156.8M at +10%). Among the synthetic inputs it moves most with pipeline take-or-pay share (synthetic, -$31.2M at -10% and +$32.8M at +10%). Pipeline capacity raises cost whichever way it moves. Less pipeline capacity leaves more demand to storage, peaking or going unserved, and more of it raises the take-or-pay bill, which is owed on the contracted capacity whether or not the gas is needed. The unmoved plan misses the 98% worst-case target (R2). Each of these moves alone makes it meet the target: -10% demand level, +10% storage capacity, +10% pipeline capacity, +10% storage withdrawal limit and +10% peaking capacity.

A commitment has changed when a month gains or loses peaking, an overhaul changes month or dates, or a month's nomination differs by more than 1%.

### How far today's assumptions are from R2

The smallest move found that lets one plan meet the 98% worst-case target (R2) is 0.2% less demand. That plan costs $1,579.2M, $3.6M below the $1,582.9M of the optimised plan on today's inputs. The capacities and the withdrawal limit are assumptions, not data, so their margins are how far wrong one of them would have to be, on its own, to change the verdict. Moves are searched in steps of 0.1%. The first move column lets the commitments differ by weather year and surge state, which no real plan can. Here one plan needs no larger a move than that. A change in cost includes what the move itself saves or adds, not only what meeting R2 costs. A move in pipeline capacity also moves the take-or-pay volume owed on it.

| Input | Data | Smallest move for each case on its own | Smallest move for one plan | Cost of that plan ($M), fitted years | Change from the optimised plan | Search result |
| --- | --- | --- | --- | --- | --- | --- |
| Demand level | real | -0.2% | -0.2% | 1,579.2 | -$3.6M | found |
| Pipeline capacity | synthetic | +0.3% | +0.3% | 1,583.1 | +$0.3M | found |
| Storage capacity | synthetic | +0.9% | +0.9% | 1,580.1 | -$2.7M | found |
| Storage withdrawal limit | synthetic | +0.9% | +0.9% | 1,582.4 | -$0.5M | found |
| Peaking capacity | synthetic | +6.5% | +6.5% | 1,582.2 | -$0.7M | found |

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

The probabilities are assumptions of the twin, not measured. Unserved gas costs the filed penalty only, and repair costs and safety are left out, so on those counts the premium understates what flood risk costs. Until the storm month the plan adjusts in the same way whether or not the storm will come. It still sees each weather year's demand in advance, which could bias the premium either way. Figures per weather year are averages over the surge states, and the lowest of those averages for the optimised plan is 98.8%. The lowest single case serves 97.96% of demand, in weather year 2003 with either a 2 m surge or a 3 m surge. No commitment could serve more than 97.96% in the worst case, which the optimised plan reaches, and reaching 98% needs 84 MMcf more gas in the months that run short; in that case pipeline, storage withdrawal and peaking are all at their limits, and more of any of them would serve more.

Flood risk changed none of the optimised plan's commitments: its pipeline nominations, peaking contracts and overhaul timing are those of the plan fitted with no storm possible.

### Protecting sites from flood

The site most worth protecting is LNG-A: up to $0.40M a year to the plan, and with it protected the worst case meets the 98% target. Each row re-solves the optimised plan with that protection. The saving is the most a year of protection is worth to the plan. It holds under the surge probabilities above, which are assumptions of the twin. Unserved gas costs the filed penalty only, and repair costs and safety are left out, so on those counts the saving understates what protection is worth. The plan also sees each weather year's demand in advance, which could bias it either way. Protecting a site need not lift the worst case when another resource binds.

| Site protected | Feeds | Expected plan cost saved a year ($M) | Lowest single case served | Meets the 98% target |
| --- | --- | --- | --- | --- |
| LNG-A | peaking | 0.40 | 98.8% | yes |
| every site | | 0.40 | 98.8% | yes |

#### What meeting R2 costs

Each row is the cheapest plan that serves at least 98% of demand in every fitted weather year under every surge state (R2), with the caveats of the table above. With nothing protected no plan within today's contracts meets R2, so protection's worth under it has no dollar figure.

| Site protected | R2 met | Expected cost ($M) | Change from the optimised plan ($M) | Protection worth under R2 ($M) | Lowest single case served | Nominated (MMcf) | Peaking months | Overhaul months |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | no, today's contracted capacity rules it out | | | | | | | |
| LNG-A | yes | 1,582.45 | -0.40 | | 98.8% | 237,642 | 2027-01, 2027-02 | CS-N-1 2027-06, CS-N-3 2026-10, CS-C-2 2026-11, CS-C-4 2026-11 |
| every site | yes | 1,582.45 | -0.40 | | 98.8% | 237,642 | 2027-01, 2027-02 | CS-N-1 2027-06, CS-N-3 2026-10, CS-C-2 2026-11, CS-C-4 2026-11 |

## What-if runs

Each run changes one graph variable and reruns the whole decision cycle. Expected cost is of the fitted plan on the
baseline's weather years, so that a run fitted to a different window or to trended years is compared on the same
years. A temperature shift is the exception: it is costed on the shifted years, since those are what it asks about.

| Variable | Expected cost ($M) | Change | What moved |
| --- | --- | --- | --- |
| None (baseline) | 1,582.9 | | |
| `storm_surge_m=3` | 1,593.1 | +10.2 | Peaking availability goes from 100% to 40% in January 2027, February 2027 and March 2027; peaking availability goes from 100% to 92% in April 2027; flooding takes out LNG-A in January 2027, February 2027, March 2027 and April 2027 |
| `uptake_scale=0` | 1,583.2 | +0.3 | The programs remove 0 MMcf instead of 42 MMcf; pipeline nominations rise by 42 MMcf |
| `temperature_shift_f=-3` | 1,770.3 | +187.5 | Mean plan-year demand before programs rises by 21,330 MMcf; pipeline nominations rise by 7,900 MMcf; the CS-C-2 overhaul moves from November 2026 to October 2026; the CS-C-4 overhaul moves from November 2026 to October 2026 |
| `weather_year_count=15` | 1,583.2 | +0.3 | Mean plan-year demand before programs falls by 3,940 MMcf; pipeline nominations fall by 1,173 MMcf |
| `trend_weather_years=True` | 1,583.4 | +0.6 | Mean plan-year demand before programs falls by 5,899 MMcf; pipeline nominations fall by 1,754 MMcf |

### The weather window

| Weather years fitted | Expected cost ($M) | Lowest single case served |
| --- | --- | --- |
| 30 (baseline) | 1,582.9 | 97.96% |
| 15 | 1,583.2 | 97.96% |
| 30, trended | 1,583.4 | 97.96% |

Each plan's commitments are costed on the same 30 weather years, those of the baseline. The baseline was fitted to all of them, which favours it on cost. Those years are as recorded, not trended, which favours the baseline over a trended plan.

| Weather years replayed | Expected cost ($M), held-out years | Lowest single case served, fitted years | Scenario mean against actual months |
| --- | --- | --- | --- |
| 30 (baseline) | 1,586.1 | 97.96% | +5.2% |
| 15 | 1,555.7 | 99.5% | +3.8% |
| 30, trended | 1,539.5 | 98.4% | +2.8% |

Here the rows are judged on different years, each on its own, so their costs and worst cases are not comparable. Within a row the cost is on held-out years and the lowest case is on the fitted years, so the two columns are not on one basis. They say what each plan expects. A shorter window replays the warmer recent years, so its scenarios run closer to actual send-out but prepare the plan for less cold. In the backtest, moving the weather years along the trend takes the scenario mean against actual months from +5.2% to +2.8% with 30 years and from +3.8% to +2.6% with 15 years. The 15-year window leaves out weather year 2003, where the baseline's lowest single case falls.

#### Plans costed on the years that happened

Each of the 11 plan years starting September 2015 to September 2025 is planned from the send-out, weather and citygate prices before it: the optimised plan on the weather years as recorded, the optimised plan on the weather years moved along their trend, and the rule of thumb on the recorded ones. Each plan's commitments are then costed on that year's actual residential and commercial send-out, from the real EIA totals, at its actual citygate prices. Only the no-surge state is costed, because no storm surge is recorded in these years. Where a month has no published citygate price, its value is interpolated from its neighbours (months filled: 1).

| Strategy | Mean realised cost ($M a plan year) | Lowest share of a year's demand served | Plan years with the lowest cost, by starting year |
| --- | --- | --- | --- |
| Optimised plan, weather years as recorded | 1,475.1 | 99.5% | 4 of 11: 2017, 2018, 2024, 2025 |
| Optimised plan, weather years trended | 1,479.6 | 98.8% | 5 of 11: 2015, 2019, 2020, 2021, 2023 |
| Rule of thumb | 1,481.1 | 99.97% | 2 of 11: 2016, 2022 |

Plans within $0.05M of the cheapest in a year share it.

On average over the 11 plan years the trended plan's realised cost was $4.5M (0.3%) more than the as-recorded plan's. It was cheaper in 6 of the 11 years and dearer in 5. Year by year the difference, trended less as recorded, ran from -$20.2M to +$90.3M. The largest single difference is in the plan year starting September 2016; without that year the average difference is -$4.1M. The as-recorded optimised plan's realised cost was $6.0M (0.4%) less than the rule of thumb's on average, and in its worst year it served 99.5% of demand against 99.97%.

These are 11 years, too few to separate a small difference from luck. Supply terms, capacity, overhaul jobs, surge states and efficiency programs have no history, so every year takes those of the current plan year, month by month. Costs are in each year's own prices with the current filed fees and penalty. The adjustments after the commitments see the whole year, which flatters every plan. The earliest plan years had as few as 26 weather years to replay, not 30.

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
| Gradient boosting | 9.23 | 1,582.85 | +0.00 | 97.96% |
| Linear regression | 11.53 | 1,593.27 | +10.42 | 97.96% |
| The truth | | 1,582.85 | +0.00 | 97.96% |

On true capacity the committed nominations and peaking contracts stay, and gas nominated above what the pipeline can carry is paid for and not received. A chosen overhaul month stays, starting on its first day or on the usual date if the plan kept that, and a unit that reaches its true end of life first is out from then until the overhaul ends. A unit with no overhaul committed is out for 21 days from its true end of life. A missed failure has no penalty of its own: it costs what losing those days costs, including gas already nominated that the pipeline can no longer carry.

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
| Handcrafted (default) | 0.975 | 1,582.85 | +0.00 | 97.96% |
| Raw pixels (baseline) | 0.212 | 1,582.85 | +0.00 | 97.96% |
| Colour histogram (baseline) | 0.613 | 1,582.86 | +0.01 | 97.96% |
| The truth | | 1,582.85 | +0.00 | 97.96% |

The default embedder matches the truth on all 22 asset photos, so its added cost is zero. The added cost is +$0.00M for Raw pixels (baseline) and +$0.01M for Colour histogram (baseline). Every repair starts with the plan year and lasts at most 30 days, so these costs show only what a wrong finding does in September 2026, when the run's plan nominates 9,750 of the 28,438 MMcf the pipeline can carry.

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
5 who is never shown one. Over the plan year the offers are expected to cause 17,305 extra
enrolments, scaled to Massachusetts customer counts. They remove 42 MMcf of residential demand.

Showing each offered customer their top 3 offers is estimated to cause 1.34% incremental enrolment (enrolments per offered customer). The simulator's own probabilities put it at 1.53%, so the estimate is 13% below it. The estimate subtracts the holdout's own enrolment rate, which rests on 21 enrolments; counting noise in those alone moves the estimate by about 14% (one standard error).

The holdout gives the extra enrolments per click over every offer customers were shown. The offers the program picks are clicked more often than those, so the estimate also lets a click on them lead to an enrolment more often, by an amount learned from which clicked offers enrolled.

One world says little, so the comparison was repeated on 100 simulated worlds by `uv run python -m citygate.recsys.uptake_study 1 100`. That study takes about 20 minutes, so its figures are recorded in the code, and `citygate results` prints them without running it again. On average the estimate was 1.20% and the simulator's figure 1.24%, so the estimate was 3.8% below it, with a standard error of 2.0%. That is within two standard errors of zero, so these runs do not show that the estimate leans, though they cannot rule out a small lean. In a single world the gap varies much more: its standard deviation is 20% of the simulator's figure, and the estimate came out low in 57 of the 100 worlds. The estimator was chosen while looking at the first 10 of these worlds; on the other 90 alone it was 3.5% below the simulator's figure.

### How big should the holdout be?

Holding out 1 in 2 customers instead of 1 in 5 would move the uptake estimate's relative standard error from 17% to 16%, and forgo 26.0 MMcf of demand reduction a year instead of 10.4. The most at stake, $0.21M a year, compares with the plan's expected cost of $1,582.9M.

| Holdout | Holdout customers | Relative standard error | Forgone reduction (MMcf a year) | Value ($M a year) |
| --- | --- | --- | --- | --- |
| 1 in 2 | 1,798 | 16% | 26.0 | 0.21 |
| 1 in 5 (current) | 719 | 17% | 10.4 | 0.08 |
| 1 in 10 | 360 | 22% | 5.2 | 0.04 |
| 1 in 20 | 180 | 29% | 2.6 | 0.02 |

Value prices the forgone gas at $7,920 per MMcf, a linear approximation from two runs, with and without programs. Customers and error are for the 3,595 residential customers measured here, while the forgone gas is for all of Massachusetts; the rates are this run's own noisy estimates, and the binomial error leaves out how far the estimate moves from seed to seed. The error falls with the square root of the customers measured, so a utility measuring on all its residential customers would see a far smaller error at every size and could hold out a far smaller share. The error at 1 in 5 is larger than the counting noise quoted above because it also counts the noise in the offered customers' own rate.

## Revenue variance

Real data.

Revenue from September 2025 to August 2026 came in $383.6M above a normal-weather forecast. The variance splits into a weather effect of +$113.5M, a volume effect of -$299.2M, a mix effect of +$39.9M and a price effect of +$529.4M.

## Text-to-SQL agent

The agent has 37 benchmark questions with stored SQL. Offline, it answers a question only
when it means the same as one of them, and declines the rest. That is retrieval of known questions, not a
language model. This run measured no live-model accuracy.

## Brief

The baseline brief makes 207 claims, each with its SQL and value stored. 101
recompute their value from lower-level rows and 106 read back a stored row.
