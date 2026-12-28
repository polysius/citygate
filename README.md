# citygate

citygate is a digital twin of a Massachusetts gas utility. It makes one decision: the gas supply plan for the
twelve months after the last month of published deliveries. The plan sets each month's pipeline nomination,
the months that contract peaking gas, and the month of each turbine overhaul that can still move. Twelve
earlier projects feed that plan, report on it or teach it. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) shows
where each one lives in the code.

The plan is a two-stage mixed-integer program. It commits before the plan year starts. Then, for each weather
year it replays from real Boston weather (30 by default) and each storm-surge state it weighs, it sets storage,
peaking calls, resale and unserved gas at the lowest cost. Each run ends with an HTML brief for a supply planner.

## What the brief tells you

Each run writes `brief-<run id>.html` under `out/` in the data folder, `data/out/` by default. Every figure in
it links to an entry that names the artifact or filed page it rests on and gives a SQL query that returns it.

The bottom line compares the optimised plan with a rule of thumb. The rule of thumb buys the forecast plus a
reserve, contracts peaking gas for December to February and keeps overhauls on their usual dates. Both plans
are costed on weather years held out from the fit. The brief recommends the optimised plan only when it saves
at least 0.5% of the rule of thumb's cost there and serves no less. Its expected service, its worst held-out
year and its worst fitted case must each be within 0.05 points of the rule of thumb's, and its verdict on each
requirement no worse. Otherwise the brief says why the figures do not settle the choice. The recommendation is marked "My analysis:" because it is a
judgement and not a cited figure.

The brief also shows the following:

- Whether the plan meets R2: at least 98 percent of demand served in every fitted weather year under every
  storm surge, judged on the single worst case.
- When the plan misses R2, whether contracted capacity rules the target out, whether protecting a flooded
  site would meet it, and the smallest move in one synthetic capacity or limit, and the move in demand, that
  would let one plan meet it.
- The plan month by month. One table gives each month's nomination, peaking contract, overhaul starts and
  expected demand. These are the commitments. A second table gives the storage, peaking and unserved gas the
  plan expects each month once the weather is known, as an average over the weather years.
- What changed since the previous run of the same graph: cost, service, peaking months, nominations, overhaul
  months, demand, price and settings. It does not say which input moved which part of the plan.
- Flood risk, turbine maintenance, the forecast, the contract terms, last year's revenue variance and model
  quality.

## How far to trust it

The demand history, the weather and the prices are real. The contracted capacities, fees and penalties are
synthetic assumptions, written into a synthetic filing that the twin then reads. The turbines, inspection
photos, customers and storm-surge chances are synthetic too.

The R2 verdict turns on the synthetic capacities. It says whether these assumed contracts can serve the demand
that real weather years give. It says nothing about the real utility's contracts. When the brief names a
capacity move that would meet R2, it says that the capacities are assumptions of the twin, so the verdict turns
on how accurate they are. Read the size of that move before you treat the verdict as a finding.
[RESULTS.md](RESULTS.md) gives the moves for the committed data under "How far today's assumptions are from
R2". When the solver runs out of time before it can tell whether any plan within today's contracts meets R2,
the brief says that the solver could not tell.

The brief and RESULTS.md state these other limits where they apply:

- In sample, the optimised plan is costed on the weather years it was fitted to, which flatters it. The
  held-out figures are the fair test.
- After the commitments, each plan sees the whole weather year's demand when it sets storage and peaking. That
  flatters every plan.
- The surge chances are assumptions, not a measured return-level curve: no damaging surge 86%, 1 m 10%, 2 m
  3% and 3 m 1%. Flood figures price unserved gas at the filed penalty only and leave out repair costs and
  safety.
- What choosing the overhaul months saves is gross. The plan assumes enough crews for any number of
  overhauls in a month, and it charges nothing for bringing an overhaul forward.

The plan year's prices are not a forecast. Each month's price is the mean real citygate price of that calendar
month over the last three complete years (`citygate_prices_for_plan` in `src/citygate/decision/planning.py`).

RESULTS.md also compares the demand scenarios with the send-out that followed in past plan years, and costs
plans for those years on what happened. It gives rough ranges for the value of the stochastic solution and of
perfect information, from re-solving the plan on resampled weather years.

## Run it

You need [uv](https://docs.astral.sh/uv/). uv installs Python 3.13 if you do not have it.

```
uv sync
uv run citygate demo
```

The demo needs no network or GPU. It writes the synthetic world, builds the warehouse, runs the decision cycle
and prints the plan, the capacity each asset loses and the path of the brief. With `OMP_NUM_THREADS=1`, one
demo took 77 seconds on a shared 4 CPU Linux machine at a load average of about 4.5, nearly all of it CPU time.
Without that setting the numerical libraries start their own threads, and on a busier machine runs have taken
several minutes.

Runs write under `data/`. Set `CITYGATE_DATA_DIR` to write somewhere else, after copying `data/real` into
that folder, since the runs read the real sources from there. Set `CITYGATE_SEED` to change the
seed from 7.

To ask what happens if something changes, set a graph variable and run again. Each run regenerates the world
and solves the whole cycle. A certain surge, as with `storm_surge_m=3`, leaves one surge state, so the plan
solves 30 cases instead of 120 and the run is quicker than the default.

```
uv run citygate run --set storm_surge_m=3
uv run citygate run --set uptake_scale=0
uv run citygate run --set temperature_shift_f=-3
```

| Variable | Default | Meaning |
|---|---|---|
| `storm_surge_m` | 0 | A storm surge that is certain to happen, in metres at the coast; 0 leaves it to chance |
| `flood_risk_scale` | 1 | Multiplier on the chance of each surge state; 0 means no flood risk. Ignored when `storm_surge_m` is set |
| `storm_month_index` | 4 | Plan month the storm hits; 0 is the first plan month (September with the committed data), so 4 is January |
| `uptake_scale` | 1 | Multiplier on the enrolments the efficiency programs cause; 0 turns the programs off |
| `temperature_shift_f` | 0 | Degrees F added to every weather year; negative is colder |
| `weather_year_count` | 30 | How many recent complete weather years the scenarios replay; at least 10 |
| `trend_weather_years` | false | Move each replayed weather year along the warming trend to the plan year's climate |

## Other commands

These commands read the warehouse that a run writes, so run the demo first.

```
uv run citygate console
uv run citygate chart plan
uv run citygate ask "which plan month has the highest nomination?"
uv run citygate learn
uv run citygate serve --port 8000
```

- `citygate console` opens a terminal UI with tabs for the plan, the forecast, asset health, questions,
  lineage and the Academy. Press `1` to `6` to switch tabs and `q` to quit.
- `citygate chart plan` and `citygate chart forecast` draw a chart in the terminal. Ghostty, kitty and WezTerm
  show it as a PNG through the kitty graphics protocol. Other terminals get a Unicode chart.
  [contrib/ghostty](contrib/ghostty) has a Ghostty config with matching colours.
- `citygate ask` answers questions with read-only SQL over the warehouse, or with page-cited passages from the
  filings. Offline, it answers a data question only when it means the same as one of its benchmark questions,
  and declines the rest. To have Claude write the SQL, run `uv sync --extra llm`, sign in with
  `ant auth login` or set `ANTHROPIC_API_KEY`, then add `--live`.
- `citygate learn` plays one session of the Academy, which teaches how the twin works and grades SQL exercises
  against the twin's warehouse.
- `citygate serve` starts an HTTP API on `127.0.0.1` with the plan, capacity, forecast, recommendations,
  lineage, questions, the brief and an inspection photo search. Open `http://127.0.0.1:8000/docs` for the
  routes.

`citygate graph palette` needs no run. It lists every kind of node you can wire into a graph.

[RESULTS.md](RESULTS.md) is written by a command, so its numbers are not copied by hand. Do not edit it.

```
uv run citygate results
```

It runs the decision cycle on seed 7 and five what-if runs in a temporary data folder, then reads each number
from the warehouse those runs wrote. It also replans past plan years, refits the plan for the sensitivity
table, prices the turbine and inspection model errors and resamples the weather years. With `OMP_NUM_THREADS=1`
it took about 9 minutes on the same machine at a load average of about 5. `--data-dir DIR` keeps the runs, and
`--out FILE` writes the page somewhere else.

## Where to look next

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): where each part lives, how it reaches the plan, and the rules
  a change must keep.
- [RESULTS.md](RESULTS.md): every measured figure, with the data it rests on.
- [docs/PROVENANCE.md](docs/PROVENANCE.md): what was ported from each project, what was left out, and why.
- [docs/decisions.tsv](docs/decisions.tsv): each design decision made while building the twin.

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

## Data

- **Real.** Massachusetts gas deliveries, prices and customer counts from the EIA, and daily Boston Logan
  temperatures from NOAA. All three files are in `data/real`.
- **Derived.** Daily send-out spreads each real monthly total over its days in proportion to a fitted base
  load plus heating degree days. Every derived month sums back to the published total.
- **Synthetic.** Turbine telemetry, inspection photos, customers, offers and their events, and the regulatory
  filings with their contract terms. Seeded generators write all of them to `data/synthetic`.

Every gold table carries a `source` column, and the brief names its real, derived and synthetic sources.
RESULTS.md labels each section with the data it rests on.

## Test it

```
uv run pytest -m "not slow"
uv run pytest
uv run ruff check .
```

The first command runs what CI runs. The second adds the slow tests, which include a full what-if run of the
graph and a check of every claim in a real brief.

## License

MIT. See [LICENSE](LICENSE).
