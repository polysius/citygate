# Where each project went

citygate combines twelve earlier projects. This page lists, for each one, the module it became, what was
ported, what was left out, and why. The figures under "Source results" are what each source project
published about itself. They are not results of citygate, which are in [RESULTS.md](../RESULTS.md).

Repositories that are personal tooling, coursework or a website were left out on purpose.

## lakehouse-pipeline

- **Became:** `src/citygate/lakehouse`, the bronze, silver, quality-gate and gold layers every module reads.
- **Ported:** the checksummed, idempotent loader that writes its manifest last; cleaning rules as plain data
  with a reason for each reject; row-count thresholds from the median of history; the batch gate and its
  alert text; the star-schema layout.
- **Left out:** Databricks, PySpark, Delta, dbt, Great Expectations, Airflow, Tableau, and the NYC taxi
  data. DuckDB runs the same layers on a laptop. The decision graph replaces Airflow.
- **Source results:** 41.2M rows loaded over 12 months, and a planted bad month was caught and quarantined.

## lstm-load-forecasting

- **Became:** `src/citygate/forecast`, which forecasts daily send-out.
- **Ported:** the Forecaster protocol, seasonal naive, rolling-origin folds with a purge gap, MASE,
  split-conformal intervals, PSI drift and the champion and challenger gate.
- **Changed:** the backtest and the production forecast see only the weather known on the day the forecast is
  made. A score given the actual weather is kept as a diagnostic. Each month is also forecast whole and
  compared with the published EIA total, by a model refitted every third month on what is known the day
  before the month starts. Its signed bias is reported beside its error.
- **Left out:** the LSTM, MLflow, ONNX serving, FastAPI, Prometheus, Grafana and the EIA client. The LSTM
  lost to seasonal naive in the source project, so it was not worth the torch dependency.
- **Source results:** on UCI electricity load, the LSTM had MASE 1.03 to 1.19 against 0.74 for seasonal
  naive, and ONNX serving took 1 ms per sequence.

## forecast-to-decision

- **Became:** `src/citygate/decision`, the supply plan that every other module feeds. Its committed
  Massachusetts gas and Boston weather data became `data/real`.
- **Ported:** the expected-cost mixed-integer plan on OR-Tools SCIP, the rule-of-thumb baseline, the
  revenue variance split into weather, volume, mix and price, the normal-weather regression, and
  weather-year scenarios (in `forecast`).
- **Changed:** capacity is now a value per month, so outages land in the months they happen. Contract terms
  come from the filed supply plan document. Take-or-pay is owed on the contracted pipeline capacity, even in
  a month that cannot receive it. Both strategies are also scored on weather years they were not fitted to.
  The plan chooses the month of each turbine overhaul. Service is also judged on each strategy's single
  worst weather year and storm surge, beside a ceiling on what any commitment could serve in that case, so
  a shortfall can be told apart as a capacity limit or a planning choice. The number of weather years the
  scenarios replay is a graph variable, and so is moving them along the warming trend; a plan fitted to
  another window or to trended years is also costed on the default 30 years as recorded, so they are compared on
  the same years. The optimised plan is also compared with a plan for an average winter and with perfect
  foresight of each weather year. The plan also solves for the cheapest plan that meets R2, and, when the
  optimised plan misses R2, for the smallest move in one capacity or limit, or in demand, that would let one
  plan meet it.
- **Left out:** the Excel workbook, the Power BI export and the business summary.
- **Source results:** over three plan years the optimised plan cost $5,053M against $5,077M for the rule of
  thumb.

## sensor-edge-ai

- **Became:** `src/citygate/assets`, the health of the compressor station turbines.
- **Ported:** the C-MAPSS column layout, operating-condition normalisation, sensor selection, the RUL cap of
  125, windowed features, the linear and gradient-boosting baselines, the isolation forest, fault injection,
  RMSE and the NASA score. The test-fleet generator became the synthetic telemetry generator.
- **Changed:** one turbine cycle counts as four days, so a predicted end of life can fall in any plan month.
  An overhaul that still has slack is no longer a fixed outage. It is a decision in the supply plan.
  RESULTS.md now judges the remaining-life models by what their errors cost the plan.
- **Left out:** the LSTM, the 1D-CNN, the autoencoder, the Gaussian-process failure forecast, ONNX INT8
  export and the Kafka streaming demo. Gradient boosting beat the networks in the source project.
- **Source results:** test RMSE on FD001 was 14.53 for gradient boosting and 16.10 for the LSTM.

## visual-search

- **Became:** `src/citygate/vision`, which classifies inspection photos against a labelled defect library.
- **Ported:** the gallery index (exact numpy search returns the same neighbours as FAISS IndexFlatIP), the
  Searcher, recall@k and average precision, the preprocessing, and the FastAPI upload app with its limits.
- **Changed:** a colour-histogram embedder is scored beside raw pixels, as a harder baseline for the default.
  RESULTS.md now judges the embedders by what their errors cost the plan.
- **Left out:** LoRA contrastive training, ONNX export, YOLO cropping (AGPL licence) and the product
  datasets. CLIP stays as an optional extra (`uv sync --extra clip`).
- **Source results:** on Stanford Online Products, CLIP with LoRA reached recall@1 0.831.

## two-stage-recsys

- **Became:** `src/citygate/recsys`, which recommends efficiency offers and turns enrolments into demand
  reduction.
- **Ported from Rust to Python:** the time split and leakage check, popularity, recent popularity,
  item-item CF, implicit ALS, candidate merging, ranking features, ranking metrics, and the A/B statistics.
  LightGBM lambdarank stands in for the hand-written LambdaMART, which the source project measured at
  parity (NDCG@10 0.852 against 0.855).
- **Changed:** uptake is incremental. The utility never shows offers to 1 customer in 5, and only the
  enrolments beyond what that holdout does on its own count. An offer's enrolment probability is its click
  probability times the extra enrolments each click brought, scaled by how that offer's clicks convert
  against the average. The A/B statistics compare the two groups. RESULTS compares the estimate with the
  simulator's own enrolment probabilities, states the noise that the holdout's few enrolments put on it, and
  prints the same comparison recorded over 100 simulated worlds.
- **Left out:** the two-tower model, the Redis cache and the axum server. This machine had no Rust
  toolchain, and the twin needed one language.
- **Source results:** on Amazon Video Games, the ranker gained 19% NDCG@10 over recent popularity.

## filings-rag

- **Became:** `src/citygate/docs`, which parses the utility's filed documents and reads the contracted supply
  terms out of the gas supply plan.
- **Ported:** the HTML parser with physical pages and tables, the section-aware chunker and the BM25 index.
- **Changed:** the parser is small and reads only the filings the twin writes. A supply term filed in an
  unexpected unit is rejected.
- **Left out:** the EDGAR client, the 10-K extraction loop, retrieval evaluation, fixed-size chunking, the
  Claude bridge script, the XBRL scoring and the corpus CLI. The twin never ran them.
- **Source results:** none were published. The source project was not yet run on real filings.

## nl-analytics-agent

- **Became:** `src/citygate/agent` and `citygate ask`, which answer questions over every gold and artifact
  table.
- **Ported:** the read-only SQL guard, the input and output guardrails, the hybrid schema retrieval with
  rank fusion, the repair loop, the benchmark harness, execution-accuracy scoring and the regression gate.
- **Changed:** Postgres became DuckDB, and the guard now also rejects DuckDB's file readers. LangGraph became
  an explicit state machine. A TF-IDF leg replaces the embedding search. Offline, a question matches a
  stored one only when both mean the same, and the rest are declined. DuckDB external access is off on the
  connection the agent queries.
- **Left out:** pgvector, the cross-encoder rerank, Langfuse tracing, the LLM judge and the MCP server.
- **Source results:** 92.9% execution accuracy on 56 Formula 1 questions, with 17 of 17 attacks stopped.

## XCOM123

- **Became:** `src/citygate/graph`, the visual-scripting runtime that runs the decision cycle, and
  `src/citygate/hazard`, the storm-surge flood model.
- **Ported:** the node registry, typed pins with conversion rules, loop rejection, validation, the JSON graph
  format, and the interpreter (Exec wires, pure nodes memoised per step, and the step and depth limits).
  The MAC-grid shallow-water solver now floods the twin's coast.
- **Changed:** pins can carry artifacts, and the run records lineage from the artifacts each node reads.
  The surge is a 12.4 hour storm tide, so water has to travel inland, and the bed has Manning friction. A
  `flow.fail` node ends a run that fails its quality gate as failed.
- **Flood risk:** the base plan weighs surge states with assumed probabilities, and each scenario is a weather
  year under one state. `flood_risk_scale` multiplies the chance of each surge. The plan stores what the risk
  adds to expected cost. On seed 7 that premium moves no first-stage commitment, even when a 3 m surge is
  certain, because only LNG-A floods and peaking stays worth contracting. Until the storm month the plan's
  monthly adjustments are the same in every surge state, so it cannot act on a storm before it comes; on seed 7
  that changes no figure. The plan is also solved again with each flooded site protected: protecting LNG-A
  saves about $0.40M a year and lifts the worst case from 97.96% to 98.82%, past the 98% target.
- **Left out:** the Vulkan renderer, the ImGui graph editor, physics, crowds, animation, characters,
  materials and every game node.

## sysquest

- **Became:** `src/citygate/academy`, a learning engine with a new curriculum about how the twin works.
  Its SQL exercises are graded against the twin's own warehouse.
- **Ported:** the engine logic for XP and levels, streaks with freezes, spaced review of fading concepts,
  grading, unlocking, sessions and the daily warm-up.
- **Left out:** all lesson content, artwork and names. sysquest is private and citygate is public. Also left
  out: gems, hearts, the shop, collectables, trophies and the Electron UI.

## deep-research

- **Became:** `src/citygate/report`, the decision brief written at the end of every run.
- **Ported:** the report format only. That is the light and dark theme, bracketed source links after each
  claim, verdict tags on candidate cards, a requirement matrix, interpretation marked apart from fact, and
  a method footer.
- **Changed:** each claim stores its SQL and its value, so a test can run the query again. A claim either
  recomputes its value from rows or reads back a stored one, and the brief says which. The content is a
  supply planner's brief: a recommendation that needs a held-out saving of at least 0.5% with no worse
  service, the plan month by month, and what changed since the previous run.
- **Left out:** the report's content. deep-research is private.

## ghostty-windows

- **Became:** the target terminal for `citygate console` and `citygate chart`, plus a config in
  `contrib/ghostty`.
- **Not merged as code.** The repo is a Windows port of the Ghostty terminal: about 5,000 lines of Zig
  for a Win32 runtime on top of the upstream terminal. A data platform cannot call it as a library.
  `citygate chart` draws PNG charts inline through the kitty graphics protocol, which Ghostty supports.
