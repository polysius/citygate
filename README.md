# citygate

citygate is a digital twin of a Massachusetts gas utility. It combines twelve earlier projects into one
system built around one decision: how much gas the utility buys for the coming year, and when. The
modelling projects change what that plan decides. The others run it, question it, report on it and teach it.
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) shows where the code of each project lives and how it reaches the plan.

One run of the twin does the following:

1. It loads real EIA gas deliveries and prices and real Boston weather into a DuckDB lakehouse, beside a
   seeded synthetic world of turbines, customers, inspection photos and regulatory filings.
2. It forecasts daily send-out and turns 30 historical weather years into demand scenarios.
3. It reads the contracted pipeline, storage and peaking terms out of the filed supply plan, with the page
   each term came from.
4. It scores turbine wear, searches inspection photos for defects, and floods the coast with storm surges.
   Repairs, alerts and flooding remove capacity in the months they happen. A worn turbine also needs an
   overhaul, and the plan chooses its month.
5. It recommends efficiency offers to customers. Only the enrolments that showing an offer causes remove
   residential demand. They are measured against a holdout of 1 customer in 5 who is never shown an offer.
6. It solves a mixed-integer supply plan over every pair of weather year and storm-surge state, then writes
   an HTML brief. Each claim in the
   brief stores its SQL and its value, and a slow test runs every query again. Some claims recompute their
   value from lower-level rows. Others read back a stored row. The brief's "Turbine maintenance" section
   shows the month chosen for each overhaul and what choosing it is worth.

The run is a node graph, [graphs/decision_cycle.json](graphs/decision_cycle.json). Each step passes typed
artifacts along its wires, and the warehouse records which artifacts each result was computed from.

## Run it

You need [uv](https://docs.astral.sh/uv/). uv installs Python 3.13 if you do not have it.

```
uv sync
uv run citygate demo
```

The demo needs no network or GPU. One run took 139 seconds on a 4 CPU Linux machine that was busy with
other jobs, at a load average of about 5. It prints the plan, the
capacity lost by each asset, and the path of the brief under `data/out/`.

To ask what happens if something changes, set a graph variable and run again:

```
uv run citygate run --set storm_surge_m=3
uv run citygate run --set uptake_scale=0
uv run citygate run --set temperature_shift_f=-3
```

| Variable | Default | Meaning |
|---|---|---|
| `storm_surge_m` | 0 | A storm surge that is certain to happen, in metres at the coast; 0 leaves it to chance |
| `flood_risk_scale` | 1 | Multiplier on the chance of each surge state; 0 means no flood risk. Ignored when `storm_surge_m` is set |
| `storm_month_index` | 4 | Plan month the storm hits; 0 is September, 4 is January |
| `uptake_scale` | 1 | Multiplier on the enrolments the programs cause; 0 turns the programs off |
| `temperature_shift_f` | 0 | Degrees F added to every weather year; negative is colder |
| `weather_year_count` | 30 | How many recent complete weather years the scenarios replay; at least 10 |
| `trend_weather_years` | false | Move each replayed weather year along the warming trend to the plan year's climate. Off by default: in RESULTS, plans for past years cost less with it in most years and far more in one with a cold March |

## Use the results

```
uv run citygate console
uv run citygate chart plan
uv run citygate ask "which plan month has the highest nomination?"
uv run citygate ask "what does the supply plan say about storm resilience?"
uv run citygate learn
uv run citygate serve --port 8000
uv run citygate graph palette
```

- `citygate console` opens a terminal UI with tabs for the plan, the forecast, asset health, questions,
  lineage and the Academy. Press `1` to `6` to switch tabs and `q` to quit.
- `citygate chart plan` and `citygate chart forecast` draw a chart in the terminal. In Ghostty, kitty or
  WezTerm the chart is a PNG image shown through the kitty graphics protocol. Other terminals get a Unicode
  chart. [contrib/ghostty](contrib/ghostty) has a Ghostty config with matching colours and a key that opens
  the console.
- `citygate serve` starts an HTTP API on `127.0.0.1` with routes for the plan, capacity, forecast,
  recommendations, lineage, questions and the brief. `GET /plan` includes a `maintenance` list with the
  chosen month of each overhaul that can move, each strategy's single worst case and the capacity ceiling.
  It also lists the value of protecting each flooded site, and each strategy's cost and worst case on the latest
  30 weather years. The console's Plan tab shows the protection table, and the 30-year figures when a run used
  another window or trended years. Both also compare the optimised plan with a plan for an average winter and
  with perfect weather foresight, and `GET /plan` says whether the run used trended weather years.
  The Plan tab and the `service_target` list of `GET /plan` show whether R2 can be met within today's contracts,
  with nothing protected and with each flooded site protected, and where it can, what the cheapest plan that does
  costs. When the plan misses R2, the Plan tab and the `break_even` list of `GET /plan` say how far each capacity
  or demand would have to move for one plan to meet it.
  `GET /forecast` includes each model's month-ahead MAPE and signed bias. `POST /inspect/search` takes an inspection photo and
  returns the nearest defect photos. Open `http://127.0.0.1:8000/docs` for the full list.

- `citygate ask` answers questions with read-only SQL over the warehouse, or with page-cited passages from
  the filings. By default it runs offline. Offline, it answers a data question only when it means the same
  as one of its benchmark questions. It declines the rest and says why. Filing questions go to a keyword
  search that returns passages with their pages. Install the `llm` extra and sign in to the Anthropic API to have Claude write the SQL:
  `uv sync --extra llm`, then `ant auth login` or set `ANTHROPIC_API_KEY`, then add `--live`.
- `citygate learn` plays one session of the Academy. It teaches how each part of the twin works, and it
  grades SQL exercises against the twin's own warehouse.
- `citygate graph palette` lists every kind of node you can wire into a graph.

## How the parts change the plan

| Step | Artifact | What it changes in the supply plan |
|---|---|---|
| `forecast.scenarios` | `ScenarioSet` | The demand the plan must meet in each weather year |
| `recsys.uptake` | `DemandAdjustment` | Residential demand removed by enrolments the programs cause |
| `docs.supply_terms` | `SupplyTerms` | Contracted capacities, fees and penalties, each cited to a page |
| `assets.health` | `AssetHealth` | Which compressor turbines need an overhaul or raise an anomaly alert |
| `vision.inspect` | `InspectionFindings` | Repair outages for assets whose photos show a defect |
| `hazard.flood` | `FloodImpact` | Outages at sites each storm-surge state floods |
| `assets.capacity` | `Capacity` | Monthly availability, and the window for each overhaul that can still move |
| `decision.plan` | `SupplyPlan` | Monthly nominations, peaking contracts and the month of each overhaul |

The plan is compared with a rule of thumb and, when an overhaul can move, with the same optimiser held to
the usual overhaul dates. Each strategy is also costed on weather years it was not fitted to.

What choosing the overhaul months saves is a gross figure. The optimiser sets no limit on how many overhauls
share a month, so it assumes enough crews. It also charges nothing for bringing an overhaul forward, though an
earlier overhaul brings the next one forward too.

`tests/integration` proves each link. Each test changes one upstream artifact and asserts that the plan
moves. Without the programs the plan costs more. A 3 m surge cuts January peaking. The plan obeys the
pipeline capacity read from the filing. It moves a winter overhaul to a cheaper month, and a turbine closer
to failure gets its overhaul sooner.

## Flood risk

The plan does not know whether a storm will come, so it weighs four surge states: no damaging surge (0.86),
1 m (0.10), 2 m (0.03) and 3 m (0.01). These probabilities are an assumption of the twin, not a measured
return-level curve. Each scenario is one weather year under one surge state.

The flood risk premium is the expected cost with flood risk less the expected cost of planning as if no
storm could happen. On seed 7 it is about $0.4M ([RESULTS.md](RESULTS.md) has the exact figure). It moves
no decision. Nominations, peaking months and overhaul months stay the same, even under a certain 3 m surge
(`storm_surge_m=3`), because only the coastal plant LNG-A floods and peaking is still worth contracting. A
plan can price a risk without changing any decision, and that is a finding.

The commitments are fixed before the plan year starts. Each month's storage, peaking and resale are
adjusted later, and until the storm month they are the same whether or not a storm will come. The plan does
see each weather year's demand in advance, which could bias the premium either way. Unserved gas costs the
filed penalty only, and repair costs and safety are left out, so on those counts the premium understates what
flood risk costs.

The brief's requirement R2 asks for 98 percent service in every fitted weather year under every surge, and
it is judged on the single worst case, not on averages. For each case the plan also stores a ceiling: the most
any commitment could serve, ignoring cost. On seed 7 the worst case sits at that ceiling for both the optimised
plan and the rule of thumb. R2 therefore fails for lack of capacity, not because of a planning choice.
[RESULTS.md](RESULTS.md) gives how much more gas the target would need and which resources are at their limit.

The twin also solves the plan again with each flooded site protected. On seed 7 only LNG-A floods, and protecting
it saves about $0.40M of expected cost a year and lifts the worst case from 97.96% to 98.82%. That saving rests
on the assumed probabilities. It leaves out repair costs and safety and prices unserved gas at the filed penalty
only, so on those counts it understates what protection is worth. The weather foresight could bias it either
way.

The console's Plan tab shows each surge state beside the premium, and each strategy's worst case beside the
ceiling. `GET /plan` returns all of these, `citygate ask` can answer what flood risk adds, and the Academy's
supply section teaches it.

## Results

[RESULTS.md](RESULTS.md) is written by a command, so its numbers are not copied by hand:

```
uv run citygate results
```

It runs the decision cycle on seed 7 and the what-if runs `storm_surge_m=3`, `uptake_scale=0`,
`temperature_shift_f=-3`, `weather_year_count=15` and `trend_weather_years=True` in a temporary data folder. It
then reads each number from the warehouse those runs wrote. It also plans eleven past plan years with and without
the trend and by the rule of thumb, and costs each plan on the year that followed. `--data-dir DIR` keeps the runs, and `--out FILE` writes somewhere else.

## Where the twelve projects went

| Project | Module | Role in the twin |
|---|---|---|
| lakehouse-pipeline | `lakehouse` | Bronze, silver, quality gate and gold in DuckDB |
| lstm-load-forecasting | `forecast` | Backtested daily send-out forecasts with conformal intervals |
| forecast-to-decision | `decision`, `data/real` | The supply plan, revenue variance and the real data |
| sensor-edge-ai | `assets` | Turbine remaining life and anomaly alerts |
| visual-search | `vision` | Defect search over inspection photos |
| two-stage-recsys | `recsys` | Offer recommendations and program demand reduction |
| filings-rag | `docs` | Page-cited retrieval and supply terms from the filings |
| nl-analytics-agent | `agent` | Guarded text-to-SQL over the whole warehouse |
| XCOM123 | `graph`, `hazard` | The node-graph runtime and the storm-surge solver |
| sysquest | `academy` | The learning engine, with a new curriculum |
| deep-research | `report` | The cited brief format |
| ghostty-windows | none as code; `contrib/ghostty` holds a config | The terminal the console and inline charts target |

[docs/PROVENANCE.md](docs/PROVENANCE.md) lists what was ported from each project, what was left out, and
why. [docs/decisions.tsv](docs/decisions.tsv) logs each design decision made while building the twin.

## Data

- **Real.** Massachusetts gas deliveries, prices and customer counts from the EIA, and daily Boston Logan
  temperatures from NOAA. All three files are in `data/real`.
- **Derived.** Daily send-out comes from spreading each real monthly total over its days in proportion to a
  fitted base load plus heating degree days. Every derived month sums back to the published total.
- **Synthetic.** Turbine telemetry, inspection photos, customers, offers and their events, and the
  regulatory filings. Seeded generators write all of them to `data/synthetic`. Each generator builds in
  real structure, such as degradation physics, defect textures and customer preferences, so the models
  have something to learn.

Every gold table carries a `source` column, and every brief names its real and synthetic sources. Results
measured on synthetic data are labelled that way in [RESULTS.md](RESULTS.md).

## Test it

```
uv run pytest -m "not slow"
uv run pytest
uv run ruff check .
```

The first command runs what CI runs. The second adds the slow tests, which include a full what-if run
of the graph and a check of every claim in a real brief.

## License

MIT. See [LICENSE](LICENSE).
