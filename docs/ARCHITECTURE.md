# How citygate is built

This page is for a teammate who has read the [README](../README.md) and now needs to find their way around the
code. It shows the decision cycle, then takes the twelve folded projects in turn, then lists the rules a
change must keep. [PROVENANCE.md](PROVENANCE.md) says what was ported from each project and what was left out.
This page says where that code sits now and how it touches the supply plan.

Paths are relative to the repository root.

## The decision cycle

Every run executes one node graph, `graphs/decision_cycle.json`. `build_decision_cycle` in
`src/citygate/pipeline.py` writes that graph in code against the live node registry, so a wire to a pin that
does not exist fails there and not in a hand-edited file. `uv run citygate graph build` saves it as JSON, and
`tests/integration/test_decision_cycle.py` checks that the file and the builder agree.

A run starts at `event.start` and follows Exec wires one node at a time (`src/citygate/graph/interpreter.py`).
Data wires carry values but do not order the run. Most of them carry an artifact, a frozen dataclass from
`src/citygate/core/contracts.py` such as `ScenarioSet` or `SupplyPlan`. Each artifact owns its rows.

When a node sets an artifact on an output, `RunContext.save` in `src/citygate/core/run.py` writes the
artifact's rows to `art_*` tables keyed by `run_id` and `artifact_id`. It also adds a row to `artifacts`, and
a row to `lineage` for each artifact the node read. Lineage therefore comes from the wiring. No node writes
it. Each run gets a row in `runs` with its variables and its status.

Every analysis step takes the `LakehouseBuild` as an input. The step does not need the data on that wire,
because it reads gold tables from the warehouse. The wire is there so that lineage records which build the
step read, and so that the step fails if no build has run. Exec wires alone set the order.

`tests/integration/test_decision_cycle.py` runs the cycle once, then reruns one node with one input changed and
asserts that the plan moves. Without the programs the plan costs more. A 3 m surge cuts the peaking capacity the
plan has in the storm month. The plan obeys the pipeline capacity read from the filing, and a turbine closer to
failure has its overhaul brought forward.

The diagram below is generated from the JSON file. Thick arrows are Exec wires and thin arrows are data wires,
labelled with the artifact they carry. Boxes are grouped by the package that registers the node kind. The
graph runtime's own nodes, such as `flow.branch` and `variable.get`, stand outside the groups.

<!-- decision-cycle diagram: begin. Regenerate with `uv run python -m citygate.graph.mermaid` -->
```mermaid
flowchart TB
    n1["event.start"]
    n4["flow.branch"]
    n5["flow.fail"]
    n19["variable.get storm_surge_m"]
    n20["variable.get storm_month_index"]
    n21["variable.get flood_risk_scale"]
    n22["variable.get uptake_scale"]
    n23["variable.get temperature_shift_f"]
    n24["variable.get weather_year_count"]
    n25["variable.get trend_weather_years"]
    n26["debug.log"]
    subgraph citygate_world ["citygate.world"]
        n2["world.generate"]
    end
    subgraph citygate_lakehouse ["citygate.lakehouse"]
        n3["lakehouse.build"]
    end
    subgraph citygate_forecast ["citygate.forecast"]
        n6["forecast.train"]
        n7["forecast.scenarios"]
    end
    subgraph citygate_docs ["citygate.docs"]
        n8["docs.index"]
        n9["docs.supply_terms"]
    end
    subgraph citygate_assets ["citygate.assets"]
        n10["assets.health"]
        n13["assets.capacity"]
    end
    subgraph citygate_vision ["citygate.vision"]
        n11["vision.inspect"]
    end
    subgraph citygate_hazard ["citygate.hazard"]
        n12["hazard.flood"]
    end
    subgraph citygate_recsys ["citygate.recsys"]
        n14["recsys.recommend"]
        n15["recsys.uptake"]
    end
    subgraph citygate_decision ["citygate.decision"]
        n16["decision.plan"]
        n17["decision.variance"]
    end
    subgraph citygate_report ["citygate.report"]
        n18["report.brief"]
    end
    n1 ==> n2
    n2 ==> n3
    n3 ==> n4
    n3 -->|LakehouseBuild| n6
    n3 -->|LakehouseBuild| n7
    n3 -->|LakehouseBuild| n8
    n3 -->|LakehouseBuild| n9
    n3 -->|LakehouseBuild| n10
    n3 -->|LakehouseBuild| n11
    n3 -->|LakehouseBuild| n12
    n3 -->|LakehouseBuild| n13
    n3 -->|LakehouseBuild| n14
    n3 -->|LakehouseBuild| n15
    n3 -->|LakehouseBuild| n16
    n3 -->|LakehouseBuild| n17
    n3 -->|LakehouseBuild| n18
    n3 --> n4
    n4 ==>|true| n6
    n4 ==>|false| n5
    n6 ==> n7
    n6 -->|Forecast| n7
    n6 -->|Forecast| n18
    n7 ==> n8
    n7 -->|ScenarioSet| n16
    n7 -->|ScenarioSet| n18
    n8 ==> n9
    n8 -->|DocIndex| n9
    n9 ==> n10
    n9 -->|SupplyTerms| n16
    n9 -->|SupplyTerms| n18
    n10 ==> n11
    n10 -->|AssetHealth| n13
    n10 -->|AssetHealth| n18
    n11 ==> n12
    n11 -->|InspectionFindings| n13
    n11 -->|InspectionFindings| n18
    n12 ==> n13
    n12 -->|FloodImpact| n13
    n12 -->|FloodImpact| n18
    n13 ==> n14
    n13 -->|Capacity| n16
    n13 -->|Capacity| n18
    n14 ==> n15
    n14 -->|Recommendations| n15
    n14 -->|Recommendations| n18
    n15 ==> n16
    n15 -->|DemandAdjustment| n16
    n15 -->|DemandAdjustment| n18
    n16 ==> n17
    n16 -->|SupplyPlan| n18
    n17 ==> n18
    n17 -->|VarianceReport| n18
    n18 ==> n26
    n19 --> n12
    n20 --> n12
    n21 --> n12
    n22 --> n15
    n23 --> n7
    n24 --> n7
    n25 --> n7
```
<!-- decision-cycle diagram: end -->

After you change `STEPS` or `VARIABLES` in `src/citygate/pipeline.py`, run `uv run citygate graph build` and
then `uv run python -m citygate.graph.mermaid`. The generator is `src/citygate/graph/mermaid.py`, and
`tests/graph/test_mermaid.py` fails when this diagram no longer matches the JSON file.

## Code that every project shares

- `src/citygate/core/` holds the artifact contracts (`contracts.py`), the run and its lineage (`run.py`), the
  DuckDB warehouse (`warehouse.py`), the list of sources and gold tables (`catalog.py`), the data folder and
  seed (`settings.py`), the plan year read from the data (`plan.py`) and a cache for slow pure steps
  (`memo.py`).
- `src/citygate/registry.py` gathers every node kind. Each module registers its kinds in its own `nodes.py`.
  That file is a thin adapter. It reads pins and the warehouse, calls the module's pure functions and sets one
  artifact per output.
- `src/citygate/world/` writes the seeded synthetic world, and `world.generate` is the first node of the
  cycle. `sendout.py` derives daily send-out from the real monthly totals. `terrain.py` holds the ground that
  both the asset sites and the flood solver use, so the two always agree.
- `src/citygate/cli.py` is the `citygate` command, and `src/citygate/summary.py` prints what a run decided.

## The twelve projects

The README and PROVENANCE.md name the same twelve projects. Seven of them feed the plan, and one,
forecast-to-decision, is the plan. The other four report on the plan, answer questions about it or teach it,
and change nothing in it. These are deep-research, nl-analytics-agent, sysquest and ghostty-windows, and their
sections come last. The others follow the order in which the cycle runs their code. Each section says what the
project does, where it lives, which artifact it hands to the plan or reads from it, and how its errors reach
the decision.

### The lakehouse, from lakehouse-pipeline

`src/citygate/lakehouse/` loads every source listed in `src/citygate/core/catalog.py` into DuckDB in four
layers. Bronze (`bronze.py`) loads a file once per checksum. Silver (`silver.py`, with its rules in
`rules.py`) types the rows and keeps each rejected row with its reason. The gate (`gate.py`, `thresholds.py`)
checks the row count against recent loads, the reject rate and nulls in required columns. Gold (`gold.py`)
builds the facts and dimensions that every module reads, plus the marts the agent queries. Each gold table has
a `source` column that says whether its rows are real, derived or synthetic.

`lakehouse.build` hands every later step a `LakehouseBuild`, and hands `flow.branch` a `passed` flag. It
changes no number in the plan. It decides whether a plan is made at all.

A failed check sets `passed` to false. `flow.branch` then sends the run to `flow.fail`, which ends it as
failed before the forecast, and the node logs an alert for each failing source (`alert.py`). The checks are
stored in `quality_runs`. A failing source is quarantined. Its bronze and silver tables stay for review, and
gold keeps its last good version. `tests/test_cli.py` drops one month of real gas data and asserts that the
run fails this way.

### The forecast, from lstm-load-forecasting

`src/citygate/forecast/` forecasts daily send-out. `train.py` backtests seasonal naive, an HDD regression and
two LightGBM models on rolling-origin folds (`backtest.py`, `splits.py`). `promote.py` lets a more complex
model take over only when it beats the simpler one by a set margin and its intervals cover enough days.
`conformal.py` adds intervals and `drift.py` measures weather drift. `scenarios.py` replays past weather years
through a weather-driven model to give monthly demand for the plan year. The scenarios came from
forecast-to-decision.

`forecast.train` sets a `Forecast`. `forecast.scenarios` reads it and sets the `ScenarioSet` that
`decision.plan` buys against. The `Forecast` reaches the plan only through its backtest. `weather_candidates`
in `scenarios.py` lets a model build scenarios only if it beat seasonal naive there. The 30 day point forecast
goes to the brief, the console and `GET /forecast`, not to the plan.

Forecast errors reach the decision as demand. A bias in the scenarios moves the nominations with it.
`src/citygate/forecast/scenario_backtest.py` rebuilds the scenarios for past plan years and compares them with
the send-out that followed. `src/citygate/decision/plan_backtest.py` costs plans for those years on what
happened. RESULTS.md reports both under "The supply plan" and "Plans costed on the years that happened". The
variables `temperature_shift_f`, `weather_year_count` and `trend_weather_years` change the weather the
scenarios replay.

### The filings, from filings-rag

`src/citygate/docs/` reads the utility's filed documents. `parser.py` reads paginated HTML into headings,
paragraphs and tables with their pages. `chunking.py` splits them by section, and `bm25.py` with `search.py`
gives keyword search that returns each hit with its page. `supply_terms.py` reads the contracted resources
table out of the gas supply plan.

`docs.index` sets a `DocIndex` of page-cited chunks. `docs.supply_terms` reads it and sets the `SupplyTerms`,
which hold ten contracted capacities, fees, penalties and fractions, each with the page it came from.
`decision.plan` takes its contract sizes, fees and penalties from these values (`assumptions_from_terms` in
`src/citygate/decision/assumptions.py`). The terms start as `FILED_SUPPLY_TERMS` in
`src/citygate/world/fleet.py`. `src/citygate/docs/synth.py` writes them into a synthetic filing, and the
optimiser sees only what `supply_terms.py` read back.

A term that is missing, filed twice, unreadable or filed in another unit raises `SupplyTermsError`. The node
fails and the run ends with no plan, because a value read in the wrong unit would change the plan without a
warning. The brief cites the page of each term. `citygate ask` searches the same chunks to answer questions
about the filings.

### Turbine health, from sensor-edge-ai

`src/citygate/assets/` scores the health of the twelve compressor turbines. `health.py` trains on a synthetic
run-to-failure fleet in the NASA C-MAPSS layout (`synth.py`, `data.py`). It predicts each turbine's remaining
life with gradient boosting, keeps a linear model as a baseline (`baselines.py`) and scores anomalies with an
isolation forest (`detectors.py`). `capacity.py` turns health, inspection findings and flooding into monthly
availability. Its docstring lists every outage rule and its length.

`assets.health` sets an `AssetHealth`. `assets.capacity` reads it with the `InspectionFindings` and the
`FloodImpact`, and sets the `Capacity` that `decision.plan` reads. An anomaly alert takes a turbine out for
three days. A turbine whose predicted end of life falls inside the plan year becomes a maintenance job with a
window, and the plan chooses its month (`src/citygate/decision/maintenance.py`).

An error in remaining life moves the overhaul window, so it moves the plan. `src/citygate/model_value.py`
prices that error in dollars. It plans on the model's remaining lives, costs those commitments on the true
lives that the synthetic world knows, and subtracts the cost of the plan fitted on the truth. RESULTS.md
reports the result under "Turbine health". The comparison is possible only because the turbines are synthetic
and their true lives are stored.

### Inspection search, from visual-search

`src/citygate/vision/` classifies each inspection photo by a vote of its five nearest photos in a labelled
defect library (`classify.py`, `index.py`). The default embedder is handcrafted. Raw pixels and a colour
histogram are scored beside it as baselines, and CLIP is an optional extra (`embedders.py`). `serve.py` is the
photo upload app that `citygate serve` mounts under `/inspect`.

`vision.inspect` sets `InspectionFindings`, a defect class and a confidence for each photo. `assets.capacity`
turns a finding with a confidence of 0.5 or more into a repair outage from the start of the plan year, with
the days per class in `REPAIR_DAYS`. A finding below 0.5 costs two days of reinspection.

A wrong finding adds or removes a repair outage. `src/citygate/model_value.py` prices each embedder's errors
in the same way as the turbine models, and RESULTS.md reports them under "Inspection search". Repairs start
with the plan year and last at most 30 days, which limits what a wrong finding can cost.

### Flood hazard and the graph runtime, from XCOM123

XCOM123 gave citygate two parts.

`src/citygate/graph/` is the runtime that runs the decision cycle. It holds the typed pins and the node
registry (`model.py`), graphs and their validation (`graph.py`), the JSON format (`io.py`), the interpreter
(`interpreter.py`) and the control-flow nodes such as `flow.branch`, `flow.fail` and `variable.get`
(`standard_nodes.py`). `uv run citygate graph palette` lists every node kind in the registry with its pins.
The runtime hands nothing to the plan. It runs the nodes that do.

`src/citygate/hazard/` floods the coast. `shallow_water.py` is the ported shallow-water solver. `storm.py`
runs a 12.4 hour storm tide over the ground in `src/citygate/world/terrain.py` and records the deepest water
at each asset site. Its surge states and their chances are assumptions, in `SURGE_STATE_PROBABILITIES`.

`hazard.flood` sets a `FloodImpact`. `assets.capacity` takes a site out for a number of days that grows with
the depth, from 0.3 m up (`FLOOD_DEPTH_DAMAGE`), and keeps the capacity under each surge state in
`Capacity.surge_states`. `decision.plan` weighs those states by their chances. The variables `storm_surge_m`,
`storm_month_index` and `flood_risk_scale` feed `hazard.flood`.

Flood errors reach the plan through the assumed chances. The plan stores what flood risk adds to its expected
cost and what protecting each flooded site would save. The sensitivity table in RESULTS.md moves the chances
10% each way. Graph errors stop a run instead. `load_graph` rejects a file and lists every problem before the
run starts. A node that raises ends the run as failed, and `runs.status` records it. The console reads the
latest run that finished `ok`, and so does the API unless a request names another run.

### The recommender and its holdout, from two-stage-recsys

`src/citygate/recsys/` recommends efficiency offers to customers. Retrievers propose candidates, among them
popularity and item-item CF (`baselines.py`) and ALS (`als.py`). A LightGBM lambdarank model ranks them
(`ranker.py`, `pipeline.py`). `lift.py` measures what showing offers causes against a holdout of 1 customer in
5 who is never shown one (`HOLDOUT_ONE_IN` in `domain.py`). That gives the extra enrolments per click over
every offer the log has shown. The offers the ranker picks are clicked more often, and a click on them leads to
an enrolment more often too, so `conversion.py` scales each pair's conversion against that average. The level
still comes from the holdout.

`recsys.recommend` sets `Recommendations`, whose `enroll_probability` counts only the enrolments that showing
an offer causes. `recsys.uptake` turns them into a `DemandAdjustment`, the residential demand removed in each
plan month, scaled to the Massachusetts customer count. Its assumptions are listed in `uptake.py`.
`decision.plan` subtracts the adjustment from every scenario (`adjusted_demand` in `planning.py`). The
`uptake_scale` variable multiplies it.

An error in the uptake estimate changes the demand the plan buys for. RESULTS.md compares the estimate with
the simulator's own enrolment probabilities and states the noise that the holdout's few enrolments put on it.
`_uptake_truth` in `src/citygate/results/run.py` draws those probabilities from the seed, so the recommender
never holds the answer it is judged against. One world says little, so `src/citygate/recsys/uptake_study.py`
repeats the comparison over 100 simulated worlds. The study takes about 20 minutes, so `citygate results`
prints the summaries recorded in `RECORDED_STUDY` and `RECORDED_UNSEEN_STUDY` and does not rerun it. Rerun it
after a change to the simulator, the ranker or the estimator. `holdout_design.py` prices a larger or smaller
holdout in forgone demand reduction and in dollars a year.

### The supply plan, from forecast-to-decision

`src/citygate/decision/` is the plan that every other module feeds. `optimisation.py` is a two-stage
mixed-integer program on OR-Tools SCIP. Before the plan year it commits to a pipeline nomination and a peaking
contract for each month, and to a month for each overhaul (`maintenance.py`). Once the weather is known it
sets storage, peaking calls, resale and unserved gas at the lowest cost. `assumptions.py` turns the filed terms
and the monthly capacity into the program's `SupplyAssumptions` (`assumptions_from_terms`). It also holds R2's
target, `SERVICE_TARGET`, and `find_plan_meeting_target`, the one search for a plan that meets R2.
`planning.py` turns the input artifacts into the program's inputs and its answer into a `SupplyPlan`
(`plan_supply`). The price of each plan month is the mean real citygate price of that calendar month over the
last three complete years (`citygate_prices_for_plan`). The project's committed gas and weather data became
`data/real`.

`decision.plan` reads `ScenarioSet`, `DemandAdjustment`, `SupplyTerms` and `Capacity`, and sets the
`SupplyPlan`. `decision.variance` sets a `VarianceReport` that splits last gas year's revenue miss into
weather, volume, mix and price effects (`variance.py`, `demand_model.py`). The variance report reads only real
gas and weather data and does not change the plan.

`SupplyPlan.tables` in `src/citygate/core/contracts.py` maps the plan to these tables. Every run writes the
first five. The others are written only when they have rows.

| Table | One row per | What it holds |
|---|---|---|
| `art_supply_plan` | plan month | The commitments (`nomination_mmcf`, `peaking_active`), expected demand, capacities, price, the commitments the plan would make if no storm could happen, and the expected monthly flows |
| `art_plan_outcomes` | weather year | The optimised plan's cost and service, averaged over the surge states |
| `art_plan_strategies` | strategy | Expected cost and service, in sample and held out, the single worst case, the flood risk premium and the cost on the default weather window |
| `art_plan_strategy_outcomes` | strategy and weather year | Each strategy's cost and service |
| `art_maintenance_schedule` | overhaul that can move | Its window, usual month and chosen month, with and without flood risk |
| `art_plan_surge_outcomes` | weather year and surge state | The optimised plan's cost and service beside the ceiling of `capacity_bound.py` |
| `art_site_protection` | flooded site, and every site at once | What protecting it saves and the worst case with it protected |
| `art_weather_information` | plan | The optimised plan, a plan for an average winter and perfect weather foresight |
| `art_service_target` | protection, and no protection | The cheapest plan that meets R2 with nothing protected and with each site protected, or why there is none |
| `art_break_even` | input | The smallest move in one input that lets one plan meet R2 |

The four expected monthly flows of `art_supply_plan` are `expected_storage_withdrawn_mmcf`,
`expected_storage_injected_mmcf`, `expected_peaking_mmcf` and `expected_unserved_mmcf`. Each is the mean over
the fitted weather years of that year's figure for the month, which is already the probability-weighted mean
over the surge states. They are what the optimised plan expects to do once the weather is known, not
commitments. The solver chooses each month's flows knowing the whole weather year, and where two choices cost
the same it picks one, so one month's figure is less firm than the year's total. `GET /plan` returns them for
each month, as `None` for runs written before they were stored.

`art_break_even` is written only when the optimised plan's worst case misses R2. Only the plan node asks for it
(`plan_supply(search_break_even=True)`), because the search solves the plan many times. When no run in the
warehouse has missed R2 the table does not exist, and `read_run` in `src/citygate/results/run.py` reads it as
empty. `break_even.py` moves one input at a time: pipeline capacity, storage capacity, peaking capacity and the
storage withdrawal limit up, and demand down, in steps of 0.1% up to 50%. Each row looks for two moves.
`ceiling_move` is the smallest at which every case could reach the target with commitments chosen for that case
alone. `plan_move` is the smallest at which one set of commitments meets the target in every case. It is found
with `find_plan_meeting_target`, which the service target study also uses, so the two agree on the same inputs.
`cost_musd` is that plan's expected cost and `added_cost_musd` its change from today's optimised plan. `status`
is `found`, `plan found, a smaller move may do`, `beyond 50%` or `solver could not tell`. A move is made by the
sensitivity table's `MovableInput`, so a move in pipeline capacity also moves the take-or-pay volume owed on it.
The search assumes that more capacity or less demand never makes R2 harder to meet.
`tests/decision/test_break_even.py` checks, on a small case, that the ceiling never falls as each input moves.

The plan's own errors are measured in several ways. It is compared with a rule of thumb and, when overhauls
can move, with the same optimiser held to the usual overhaul dates. Every strategy is also costed on weather
years it was not fitted to, in `HOLDOUT_FOLDS` folds. `capacity_bound.py` computes the most that any
commitment could serve in each case, so a shortfall can be told apart as a capacity limit or a planning
choice. `value_service_target` in `planning.py` solves for the cheapest plan that meets R2 in every case. Its
`status` is `met`, `ceiling_short`, `infeasible`, or `solver could not tell` when the time limit ran out with
neither a plan nor a proof. The solver stops each fit after `PLAN_TIME_LIMIT_SECONDS`, set in `nodes.py`, and
`art_weather_information`, `art_service_target` and `art_break_even` keep each fit's `relative_gap`.

Three studies in this package run only under `citygate results`, not in a run. `sensitivity.py` moves each input 10% each way
and fits the plan again. `weather_uncertainty.py` draws the weather years again with replacement, 200 times,
and solves the optimised plan and the average-winter plan on each draw. That gives rough ranges for the value of
the stochastic solution and of perfect information. `plan_backtest.py` plans past plan years and costs each plan
on the send-out and prices of its plan year as they happened. RESULTS.md reports all three.

### The brief, from deep-research

`src/citygate/report/` writes the decision brief at the end of every run, as `brief-<run id>.html` under the
data folder's `out/`. deep-research gave only the format: the light and dark themes (`theme.py`), the
bracketed source links, the verdict tags, the requirement matrix and the method footer. `render_brief` in
`page.py` puts the sections together in the order of `CONTENTS`.

| Section | Written by |
|---|---|
| Bottom line | `bottom_line` in `sections_plan.py` |
| What changed since the previous run | `sections_changes.py` |
| How to read this brief | `page.py` |
| Requirements check | `requirement_matrix` in `sections_plan.py` |
| The two plans, then the plan month by month | `candidates` in `sections_plan.py`, then `sections_monthly.py` |
| Flood risk | `sections_flood.py` |
| Turbine maintenance | `sections_maintenance.py` |
| What changed the plan, Forecast | `sections_drivers.py` |
| Contract terms and settings | `assumptions` in `sections_plan.py` |
| Last year's revenue variance, Model quality | `sections_drivers.py` |
| Evidence appendix, Method | `evidence.py`, `page.py` |

`report.brief` reads every artifact of the run and sets a `Brief`. It reports on the plan and does not change
it. It also reads the latest earlier run of the same graph that wrote a plan (`read_previous_run` in
`inputs.py`). Each claim is a row of `art_brief_claims` with its SQL and the value the brief states
(`evidence.py`). A claim either recomputes its value from lower-level rows or reads back a stored row, and the
brief says which.

The bottom line opens with a recommendation. `_recommendation` in `sections_plan.py` takes the optimised plan
only when its saving against the rule of thumb on held-out weather years is at least `MATERIAL_SAVING_SHARE`,
0.5% of the rule of thumb's cost. Its expected service, its worst held-out year and its worst fitted case must
also each be within `SERVICE_MATERIALITY`, 0.05 points, of the rule of thumb's, and its verdict on each
requirement must be no worse than the rule of thumb's. Otherwise the sentence says why the figures do not settle
the choice, naming any requirement the rule of thumb meets and the optimised plan does not. The recommendation is marked "My analysis:" and carries no claim. The R2 item
says whether the worst case meets R2. When it misses, the item says whether the ceiling rules the target out or
protecting a flooded site would meet it, and cites the smallest `plan_move` of `art_break_even` among the synthetic inputs and the move in demand. The next
item reads `art_service_target` for what meeting R2 costs, and says when the solver could not tell.

`sections_monthly.py` writes two tables. The first holds the commitments month by month and cites each
month's nomination and expected demand. The second holds the expected monthly flows of `art_supply_plan` and cites only the year's totals.
`sections_changes.py` sets this run beside the previous one: cost, service, peaking months, nominations,
overhaul months, expected demand, the mean citygate price and the settings. Each figure is cited by a query
over both runs. A month's nomination counts as moved when it changes by more than `MOVED_MMCF` (100 MMcf) or
`MOVED_FRACTION` (1%). The section says what moved, not which input moved it, and it says so when the warehouse
holds no earlier plan.

A wrong claim cannot reach the decision, but it can mislead the reader. `tests/report/test_brief.py` runs each
claim's SQL on a small built run, and the slow test `tests/report/test_real_run.py` runs it for every claim of
a real brief. Both fail when a query does not return the value its claim states.

### The text-to-SQL agent, from nl-analytics-agent

`src/citygate/agent/` and `src/citygate/ask.py` answer questions with read-only SQL over the gold tables and
every artifact table. The agent is an explicit state machine (`machine.py`) wrapped in input and output checks
(`guardrails.py`). It finds the columns a question needs by BM25 and TF-IDF (`retrieval.py`) and repairs a
query that fails. Offline, it answers a data question only when it means the same as one in `benchmark.yaml`
(`matching.py`). With the `llm` extra and `--live`, Claude writes the SQL (`llm.py`). Questions about the
filings go to the page-cited chunks of the latest successful run.

The agent reads the warehouse and does not change the plan, so a wrong answer reaches no decision. `guard.py`
allows only one SELECT over listed tables and functions, because DuckDB can read files from SQL. `evaluate.py`
scores execution accuracy on the benchmark. `regression.py` compares a benchmark report with `baseline.json`
and fails when the accuracy drops more than ten points.

### The Academy, from sysquest

`src/citygate/academy/` is a learning engine with a curriculum written for citygate, in
`src/citygate/academy/curriculum/`. The engine came from sysquest: XP and levels (`xp.py`), streaks with
freezes (`streak.py`), spaced review of fading concepts (`mastery.py`), sessions (`session.py`) and the daily
warm-up (`warmup.py`). `uv run citygate learn` plays one session, and the console has a tab for it.

The Academy teaches the plan and does not change it. A SQL exercise is graded by running the learner's query
and the gold query on the twin's own warehouse and comparing the rows (`sql_grading.py`). Live exercises
(`live.py`) write choice questions from the latest run's artifact tables, and skip a question when the data
cannot support a fair one. `tests/academy/test_curriculum.py` checks that every gold query passes the agent's
guard and runs on the real gold tables.

### The console and charts, for ghostty-windows

ghostty-windows is a Windows port of the Ghostty terminal, written in Zig. It was not merged as code. It
became the terminal that `citygate console` and `citygate chart` target, and a config in `contrib/ghostty/`.
The code in `src/citygate/console/` was written for citygate.

`app.py` is a Textual console with tabs for the plan, the forecast, asset health, questions, lineage and the
Academy. `data.py` reads one run back from the warehouse. `charts.py` draws Unicode charts and `pngchart.py`
draws the same charts as PNG. `kitty.py` shows a PNG inline through the kitty graphics protocol, which
Ghostty, kitty and WezTerm implement. `theme.py` holds the colours that the console, the PNG charts and the
Ghostty config share.

The console reports on the plan and does not change it. It reads the latest run that finished `ok`, so a
failed run never shows as the current plan.

### Code that came from no single project

- `src/citygate/serve/` is the HTTP API (`uv run citygate serve`). It serves the latest successful run
  read-only on `127.0.0.1`. Its routes reuse `src/citygate/console/data.py`, the agent through
  `src/citygate/ask.py` and the photo search from `src/citygate/vision/serve.py`. It reports on the plan and
  does not change it.
- The `src/citygate/results/` package writes RESULTS.md, as the next paragraphs describe.
  `src/citygate/model_value.py` prices the turbine and inspection model errors for it.
- `src/citygate/core/`, `src/citygate/world/` and `src/citygate/pipeline.py` are described above.

`write_results` in `src/citygate/results/run.py` runs the decision cycle on seed 7 in a temporary data folder,
or the one `--data-dir` names, then once for each what-if in `WHAT_IFS`. `read_run` reads each run's rows of the tables in `RUN_TABLES` back
from the warehouse, beside the world tables in `WORLD_TABLES`. `write_results` then computes six frames that no
run stores: the simulator's own enrolment probabilities (`eval_uptake_truth`), the scenario backtest, the model
value, the sensitivity table, the weather resamples and the plan backtest. `render_results` in `page.py` fills
`TEMPLATE` from the run tables and those frames, with one module per section.

RESULTS.md takes the break-even moves from the baseline run's `art_break_even` (`break_even.py`, under "What
moves the plan"). It takes the ranges on the value of the stochastic solution and of perfect information from
the weather resamples (`plan.py`, under "The supply plan"). The brief shows neither range.

## Conventions a contributor must keep

**A claim carries its SQL.** A figure in the brief that a reader could check goes through `ClaimBook.cite` or
`ClaimBook.cite_artifact` in `src/citygate/report/evidence.py`. Give it a query whose one column `value`
returns the stated figure, scoped to its run and artifact (`Scope.select` builds the filter). Say whether the
query recomputes the figure or reads it back. The two brief tests above fail when a query does not return its
claim's value.

**RESULTS.md is generated.** Never edit it by hand. `uv run citygate results` writes it from fresh runs, and
its first lines say so. To change a sentence or a table, change `TEMPLATE` in `src/citygate/results/page.py`
or the section's render function in `src/citygate/results/`, then run the command again.
`tests/test_results.py` tests the render functions on small tables. The command runs six decision cycles plus
the backtests, refits and weather resamples that RESULTS.md reports. One run took 11.5 minutes on a shared
4 CPU machine at a load average of 2 to 8. `--data-dir DIR` keeps the runs, and `--out FILE` writes the page somewhere else, which keeps a trial run from overwriting RESULTS.md.

**Never write into `data/`.** `data/real` holds the only committed data, the three published files, and no
code changes them. Everything else under the data folder (`synthetic/`, `warehouse/`, `out/` and `academy/`)
is written by a run and ignored by git (see `.gitignore`). Tests that need real data, and `citygate results`,
copy `data/real` into a temporary folder and point `Settings` at it. Set `CITYGATE_DATA_DIR` to keep your own
runs out of `data/` as well.

**The decision log is append only.** `docs/decisions.tsv` has one row per decision, with the columns `ts`,
`phase`, `decision`, `why`, `evidence` and `result`, separated by tabs. Never edit or delete a row. To correct
one, add a row that names the row it corrects, as the `fix` and `audit` rows do.

**Test markers.** pyproject.toml declares two markers.

- `slow` marks long tests, which pyproject.toml describes as training real models end to end. Three tests
  carry it: the real-brief claim check in `tests/report/test_real_run.py`, the end-to-end what-if in
  `tests/integration/test_decision_cycle.py` and the lakehouse speed test in `tests/lakehouse/test_build.py`.
  CI runs `uv run pytest -m "not slow"` (`.github/workflows/ci.yml`). `uv run pytest` runs them as well.
- `network` is declared for tests that need the internet. No test carries it today and nothing skips it on
  its own, so a new network test must skip itself when the network is missing.

**Run a what-if.** Set a graph variable with `--set` and run the cycle again:

```
uv run citygate run --set storm_surge_m=3
```

The variables, their types and their defaults are in `VARIABLES` in `src/citygate/pipeline.py`, and the
README's table says what each means. `--set` can repeat. `--graph` takes the path of a saved copy of the graph
to run in place of `graphs/decision_cycle.json`. Each run keeps its variables in `runs.variables_json`. To
compare runs, read the `art_*` tables by `run_id`, or see how `WHAT_IFS` in `src/citygate/results/run.py`
builds its what-if table.

## Where the figures come from

Real data enters only through `data/real`. `ma_gas_monthly.csv` holds Massachusetts gas deliveries and
residential, commercial and citygate prices from the EIA. `ma_customers_annual.csv` holds EIA customer counts.
`boston_daily_temps.csv` holds daily Boston Logan temperatures from NOAA. Daily send-out is derived from the
monthly deliveries and the weather (`src/citygate/world/sendout.py`), and each derived month sums to the
published total.

Everything else is a synthetic assumption. Seeded generators write the turbines, photos, customers and
filings, and the rest are constants in the code.

- The contracted capacities, fees and penalties are `FILED_SUPPLY_TERMS` in `src/citygate/world/fleet.py`,
  filed by `src/citygate/docs/synth.py`. The storage operating limits are defaults of `SupplyAssumptions` in
  `src/citygate/decision/optimisation.py`.
- The turbines and their telemetry come from `src/citygate/assets/synth.py`.
- The inspection photos and the defect library come from `src/citygate/vision/synth.py`.
- The customers, offers and their events come from `src/citygate/recsys/synth.py`.
- The filings come from `src/citygate/docs/synth.py`.
- The coast, the asset sites and the surge chances come from `src/citygate/world/terrain.py`,
  `src/citygate/world/fleet.py` and `src/citygate/hazard/storm.py`.

The R2 verdict rests on the synthetic capacities. R2 asks for 98 percent service in every fitted weather year
under every surge. The target is `SERVICE_TARGET` in `src/citygate/decision/assumptions.py`, and the brief words
the requirement in `REQUIREMENTS` in `src/citygate/report/sections_plan.py`. The ceiling beside the worst case is
computed from the filed capacities (`src/citygate/decision/capacity_bound.py`). So a verdict that R2 fails for
lack of capacity says that the synthetic contracts cannot serve the demand the real weather years give. It says
nothing about the real utility's contracts. `art_break_even` gives how far one capacity would have to move, on
its own, to change the verdict. RESULTS.md labels each section with the data it rests on.
