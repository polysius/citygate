"""The lakehouse build end to end, over temporary data directories."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from citygate.core.catalog import GOLD_TABLES, SOURCES, SOURCES_BY_NAME, Provenance
from citygate.core.contracts import LakehouseBuild
from citygate.core.run import RunContext
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.graph.model import NodeRegistry
from citygate.graph.testing import run_node
from citygate.lakehouse import MARTS, alerts, build_lakehouse
from citygate.lakehouse.gold import MART_SPECS, build_mart
from citygate.lakehouse.nodes import register
from tests.conftest import build_real_gold
from tests.lakehouse.conftest import read_source, write_source
from tests.timing import stopwatch

REAL_GOLD_TABLES = ("fct_weather_daily", "fct_gas_monthly", "fct_sendout_daily", "dim_customer_counts")


def _count(warehouse: Warehouse, table: str) -> int:
    return int(warehouse.query(f'SELECT count(*) AS n FROM "{table}"')["n"].iloc[0])


def _check(build: LakehouseBuild, source: str, check: str) -> pd.Series:
    rows = build.checks[(build.checks["source"] == source) & (build.checks["check"] == check)]
    assert len(rows) == 1, f"expected one {source}/{check} row, found {len(rows)}"
    return rows.iloc[0]


def _failed_checks(build: LakehouseBuild) -> set[tuple[str, str]]:
    failed = build.checks[~build.checks["passed"]]
    return set(zip(failed["source"], failed["check"], strict=True))


# --- Gold equals the plain construction ----------------------------------------------------------


def test_gold_from_the_real_sources_equals_the_conftest_gold(real_only_dir, warehouse):
    build = build_lakehouse(Settings(data_dir=real_only_dir), warehouse)
    assert build.passed, build.checks[~build.checks["passed"]]

    with Warehouse() as expected:
        build_real_gold(expected)
        for table in REAL_GOLD_TABLES:
            got = warehouse.query(f'SELECT * FROM "{table}"')
            want = expected.query(f'SELECT * FROM "{table}"')
            assert_frame_equal(got, want, check_dtype=False, obj=table)


def test_every_gold_table_has_the_catalog_columns_and_provenance(settings, warehouse):
    build = build_lakehouse(settings, warehouse)
    assert build.passed, build.checks[~build.checks["passed"]]

    for table in GOLD_TABLES:
        frame = warehouse.query(f'SELECT * FROM "{table.name}"')
        assert tuple(frame.columns) == table.columns, table.name
        assert len(frame) > 0, table.name
        assert set(frame["source"]) <= {p.value for p in Provenance}, table.name
    assert set(warehouse.query("SELECT * FROM fct_sendout_daily")["source"]) == {"derived"}
    assert set(warehouse.query("SELECT * FROM fct_weather_daily")["source"]) == {"real"}
    assert set(warehouse.query("SELECT * FROM eval_sensor_truth")["source"]) == {"synthetic"}
    assert set(build.gold_tables) >= {t.name for t in GOLD_TABLES}


def test_documents_carry_the_sha256_of_their_file(settings, warehouse):
    build_lakehouse(settings, warehouse)
    document = warehouse.query("SELECT path, sha256 FROM dim_document").iloc[0]
    from citygate.lakehouse.bronze import sha256_of

    assert document["sha256"] == sha256_of(settings.resolve(document["path"]))


def test_weather_gold_adds_tavg_and_heating_degree_days(real_only_dir, warehouse):
    build_lakehouse(Settings(data_dir=real_only_dir), warehouse)
    day = warehouse.query("SELECT * FROM fct_weather_daily WHERE date = '1989-01-01'").iloc[0]
    assert day["tavg_f"] == pytest.approx((33 + 21) / 2)
    assert day["hdd65"] == pytest.approx(65 - 27)


# --- Marts ------------------------------------------------------------------------------------------


def test_marts_have_the_documented_columns_and_agree_with_gold(settings, warehouse):
    build_lakehouse(settings, warehouse)
    for name, columns, description in MARTS:
        assert tuple(warehouse.query(f'SELECT * FROM "{name}"').columns) == columns
        assert description

    monthly = warehouse.query("SELECT * FROM metric_monthly_sendout WHERE month = '2000-01-01'")
    published = warehouse.query(
        "SELECT residential_mmcf, commercial_mmcf FROM fct_gas_monthly WHERE month = '2000-01-01'"
    )
    by_sector = monthly.set_index("sector")["mmcf"]
    assert by_sector["residential"] == pytest.approx(published["residential_mmcf"].iloc[0])
    assert by_sector["commercial"] == pytest.approx(published["commercial_mmcf"].iloc[0])

    funnel = warehouse.query("SELECT * FROM metric_offer_funnel")
    assert funnel["views"].sum() == 150 and funnel["enrolls"].sum() == 75
    assert funnel["enroll_rate"].between(0, 1).all()

    segments = warehouse.query("SELECT * FROM metric_customer_segments")
    assert segments["customers"].sum() == 40


def test_a_mart_is_built_only_when_its_inputs_exist(real_only_dir, warehouse):
    build = build_lakehouse(Settings(data_dir=real_only_dir), warehouse)
    assert warehouse.has_table("metric_monthly_sendout")
    assert not warehouse.has_table("metric_offer_funnel")
    assert not warehouse.has_table("metric_customer_segments")
    assert "metric_monthly_sendout" in build.gold_tables


# --- Missing files -------------------------------------------------------------------------------------


def test_missing_synthetic_files_are_skipped_with_a_note(real_only_dir, warehouse):
    build = build_lakehouse(Settings(data_dir=real_only_dir), warehouse)
    assert build.passed
    note = _check(build, "assets", "source_file")
    assert note["passed"] and "not generated" in note["detail"]
    assert not warehouse.has_table("dim_asset")


def test_a_missing_real_source_fails_the_build(real_only_dir, warehouse):
    (real_only_dir / "real" / "ma_gas_monthly.csv").unlink()
    build = build_lakehouse(Settings(data_dir=real_only_dir), warehouse)
    assert not build.passed
    assert _failed_checks(build) == {("gas_monthly", "source_file")}
    assert "gas_monthly" in alerts(build, warehouse)[0]
    assert not warehouse.has_table("fct_sendout_daily")  # needs the missing source


def test_sources_limits_what_is_loaded_and_rejects_unknown_names(settings, warehouse):
    build = build_lakehouse(settings, warehouse, sources=["offers", "interactions"])
    assert set(build.checks["source"]) == {"offers", "interactions"}
    assert warehouse.has_table("metric_offer_funnel")
    assert not warehouse.has_table("fct_weather_daily")
    with pytest.raises(ValueError, match="nope"):
        build_lakehouse(settings, warehouse, sources=["nope"])


# --- Idempotency --------------------------------------------------------------------------------------


def test_a_rerun_with_unchanged_files_skips_every_source(settings, warehouse):
    first = build_lakehouse(settings, warehouse)
    tables = [t for t in warehouse.tables() if t.startswith(("bronze_", "silver_", "fct_", "dim_", "eval_"))]
    before = {t: _count(warehouse, t) for t in tables}

    second = build_lakehouse(settings, warehouse)

    assert second.passed
    assert set(second.checks["check"]) == {"checksum"}
    assert set(second.checks["source"]) == {s.name for s in SOURCES}
    assert {t: _count(warehouse, t) for t in tables} == before
    assert _count(warehouse, "bronze_manifest") == len(SOURCES)
    assert second.batch_id != first.batch_id
    assert set(second.gold_tables) == set(first.gold_tables)


def test_changing_one_file_reloads_only_that_source(settings, data_dir, warehouse):
    build_lakehouse(settings, warehouse)
    offers = read_source(data_dir, "offers")
    offers.loc[0, "title"] = "Renamed offer"
    write_source(data_dir, "offers", offers)

    second = build_lakehouse(settings, warehouse)

    reloaded = set(second.checks.loc[second.checks["check"] != "checksum", "source"])
    assert reloaded == {"offers"}
    assert warehouse.query("SELECT title FROM dim_offer WHERE offer_id = 'O0'")["title"].iloc[0] == "Renamed offer"
    manifest = warehouse.query("SELECT source FROM bronze_manifest")["source"].value_counts()
    assert manifest["offers"] == 2 and manifest["weather_daily"] == 1


def test_bronze_keeps_every_value_as_text(settings, warehouse):
    build_lakehouse(settings, warehouse)
    types = warehouse.query(
        "SELECT DISTINCT data_type FROM information_schema.columns WHERE table_name = 'bronze_weather_daily'"
    )
    assert set(types["data_type"]) == {"VARCHAR"}
    manifest = warehouse.query("SELECT * FROM bronze_manifest WHERE source = 'weather_daily'").iloc[0]
    assert manifest["rows"] == 13828 and len(manifest["sha256"]) == 64


def test_a_crash_before_the_manifest_row_is_redone_without_duplicates(settings, warehouse):
    build_lakehouse(settings, warehouse)
    warehouse.execute("DELETE FROM bronze_manifest WHERE source = 'offers'")  # the state a crash would leave

    second = build_lakehouse(settings, warehouse)

    reloaded = set(second.checks.loc[second.checks["check"] != "checksum", "source"])
    assert reloaded == {"offers"}
    assert _count(warehouse, "bronze_offers") == 5 and _count(warehouse, "dim_offer") == 5


def test_an_unreadable_file_leaves_the_earlier_bronze_alone(settings, data_dir, warehouse):
    build_lakehouse(settings, warehouse)
    (data_dir / "synthetic/recsys/offers.csv").write_text("offer_id,category\nO1,rebate\n")

    second = build_lakehouse(settings, warehouse)

    assert not second.passed
    assert _failed_checks(second) == {("offers", "schema")}
    assert _count(warehouse, "bronze_offers") == 5 and _count(warehouse, "dim_offer") == 5


# --- Rejects ------------------------------------------------------------------------------------------


def test_planted_bad_rows_land_in_rejects_with_a_reason_and_not_in_gold(data_dir, settings, warehouse):
    # The time-series rows are planted past the end of each series, so they leave no hole in it.
    weather = read_source(data_dir, "weather_daily")
    bad_day = "2090-01-01"
    weather.loc[len(weather)] = {**weather.iloc[-1], "date": bad_day, "tmax_f": "40", "tmin_f": "60"}
    write_source(data_dir, "weather_daily", weather)
    gas = read_source(data_dir, "gas_monthly")
    gas.loc[len(gas)] = {**gas.iloc[-1], "month": "2090-01-01", "residential_mmcf": "-5"}
    write_source(data_dir, "gas_monthly", gas)
    interactions = read_source(data_dir, "interactions")
    interactions.loc[7, "event"] = "teleport"
    write_source(data_dir, "interactions", interactions)

    build = build_lakehouse(settings, warehouse)

    assert build.passed, build.checks[~build.checks["passed"]]
    rejects = warehouse.query("SELECT source, reason, row_json FROM silver_rejects ORDER BY source")
    assert dict(zip(rejects["source"], rejects["reason"], strict=True)) == {
        "gas_monthly": "negative_volume",
        "interactions": "unknown_event",
        "weather_daily": "tmin_above_tmax",
    }
    assert bad_day in rejects.loc[rejects["source"] == "weather_daily", "row_json"].iloc[0]
    assert warehouse.query(f"SELECT count(*) AS n FROM fct_weather_daily WHERE date = '{bad_day}'")["n"].iloc[0] == 0
    assert _count(warehouse, "fct_gas_monthly") == len(gas) - 1
    assert warehouse.query("SELECT count(*) AS n FROM fct_interactions WHERE event = 'teleport'")["n"].iloc[0] == 0
    assert _count(warehouse, "fct_interactions") == 299


@pytest.mark.parametrize(("source", "column", "value", "reason"), [
    ("assets", "resource", "wind", "unknown_resource"),
    ("defect_library", "label", "rust", "unknown_defect_label"),
    ("inspection_truth", "true_class", "rust", "unknown_defect_class"),
    ("inspections", "path", "synthetic/vision/images/nowhere.png", "missing_file_path"),
    ("documents", "path", "../escape.html", "missing_file_path"),
    ("sensor_readings", "s_4", "NaN", "invalid_s_4"),
    ("sensor_readings", "fleet", "future", "unknown_fleet"),
    ("sensor_truth", "true_rul_cycles", "-3", "negative_rul"),
    ("customers", "annual_therms", "-1", "negative_therms"),
    ("offers", "rebate_usd", "-1", "negative_amount"),
    ("interactions", "ts", "yesterday", "invalid_ts"),
    ("gas_monthly", "month", "1990-02-15", "month_not_first_of_month"),
    ("gas_monthly", "citygate_price", "n/a", "unparseable_citygate_price"),
    ("weather_daily", "tmax_f", "900", "temperature_out_of_range"),
    ("customer_counts", "residential_customers", "-1", "negative_customers"),
])
def test_each_rule_rejects_its_row_with_its_reason(data_dir, settings, warehouse, source, column, value, reason):
    frame = read_source(data_dir, source)
    frame.loc[0, column] = value
    write_source(data_dir, source, frame)

    build_lakehouse(settings, warehouse, sources=[source])

    rejects = warehouse.query("SELECT reason FROM silver_rejects WHERE source = ?", [source])
    assert rejects["reason"].tolist() == [reason]


def test_a_repeated_key_is_rejected_once(data_dir, settings, warehouse):
    offers = read_source(data_dir, "offers")
    write_source(data_dir, "offers", pd.concat([offers, offers.iloc[[0]]], ignore_index=True))

    build_lakehouse(settings, warehouse, sources=["offers"])

    assert warehouse.query("SELECT reason FROM silver_rejects")["reason"].tolist() == ["duplicate_key"]
    assert _count(warehouse, "silver_offers") == 5


def test_a_correction_that_follows_an_invalid_row_is_kept(data_dir, settings, warehouse):
    weather = read_source(data_dir, "weather_daily")
    day = weather.index[len(weather) // 2]
    correction = weather.loc[day].copy()
    weather.loc[day, "tmax_f"] = "900"
    weather.loc[len(weather)] = correction  # the same day, filed again and right this time
    write_source(data_dir, "weather_daily", weather)

    build = build_lakehouse(settings, warehouse, sources=["weather_daily"])

    assert build.passed, build.checks[~build.checks["passed"]]
    rejects = warehouse.query("SELECT reason FROM silver_rejects")
    assert rejects["reason"].tolist() == ["temperature_out_of_range"]
    stored = warehouse.query(f"SELECT tmax_f FROM fct_weather_daily WHERE date = '{correction['date']}'")
    assert stored["tmax_f"].tolist() == [float(correction["tmax_f"])]


def test_the_first_valid_row_of_a_key_wins(data_dir, settings, warehouse):
    offers = read_source(data_dir, "offers")
    later = offers.iloc[[0]].assign(title="Filed later")
    write_source(data_dir, "offers", pd.concat([offers, later], ignore_index=True))

    build_lakehouse(settings, warehouse, sources=["offers"])

    stored = warehouse.query("SELECT title FROM silver_offers WHERE offer_id = 'O0'")
    assert stored["title"].tolist() == ["Offer 0"]


# --- Quarantine --------------------------------------------------------------------------------------


def test_a_sensor_file_with_forty_percent_corrupted_rows_is_quarantined(data_dir, settings, warehouse):
    good = build_lakehouse(settings, warehouse)
    assert good.passed
    good_rows = _count(warehouse, "fct_sensor_readings")

    sensors = read_source(data_dir, "sensor_readings")
    corrupted = sensors.sample(frac=0.4, random_state=1).index
    sensors.loc[corrupted, "s_7"] = "###"
    write_source(data_dir, "sensor_readings", sensors)

    bad = build_lakehouse(settings, warehouse)

    assert not bad.passed
    assert ("sensor_readings", "reject_rate") in _failed_checks(bad)
    assert "fct_sensor_readings" not in bad.gold_tables
    assert _count(warehouse, "fct_sensor_readings") == good_rows  # the last good gold is untouched
    assert _count(warehouse, "silver_rejects") == len(corrupted)
    (text,) = alerts(bad, warehouse)
    assert "fct_sensor_readings" in text and "last good load" in text
    assert text.startswith("QUALITY ALERT: source sensor_readings")
    assert "reject_rate" in text and "40.0%" in text
    failed = warehouse.query('SELECT "check", passed FROM quality_runs WHERE batch_id = ? AND source = ?',
                             [bad.batch_id, "sensor_readings"])
    assert not failed.loc[failed["check"] == "reject_rate", "passed"].iloc[0]


def test_a_missing_month_fails_coverage_and_holds_back_everything_derived_from_gas(data_dir, settings, warehouse):
    build_lakehouse(settings, warehouse)
    sendout_before = warehouse.query("SELECT * FROM fct_sendout_daily")

    gas = read_source(data_dir, "gas_monthly")
    write_source(data_dir, "gas_monthly", gas[gas["month"] != "2003-02-01"])
    bad = build_lakehouse(settings, warehouse)

    assert not bad.passed
    assert _failed_checks(bad) == {("gas_monthly", "coverage")}
    assert "2003-02" in _check(bad, "gas_monthly", "coverage")["detail"]
    assert _count(warehouse, "fct_gas_monthly") == 452
    assert_frame_equal(warehouse.query("SELECT * FROM fct_sendout_daily"), sendout_before)
    assert {"fct_gas_monthly", "fct_sendout_daily", "metric_monthly_sendout"}.isdisjoint(bad.gold_tables)
    assert "fct_weather_daily" in bad.gold_tables  # an unrelated source is unaffected


def test_a_rejected_day_is_a_hole_in_coverage(data_dir, settings, warehouse):
    weather = read_source(data_dir, "weather_daily")
    day = weather.index[len(weather) // 2]
    weather.loc[day, "tmax_f"] = "900"  # one bad row is well under the reject-rate limit
    write_source(data_dir, "weather_daily", weather)

    build = build_lakehouse(settings, warehouse, sources=["weather_daily"])

    assert _failed_checks(build) == {("weather_daily", "coverage")}
    assert weather.loc[day, "date"] in _check(build, "weather_daily", "coverage")["detail"]


def test_the_alert_on_a_first_load_does_not_claim_a_last_good_load(data_dir, settings, warehouse):
    gas = read_source(data_dir, "gas_monthly")
    write_source(data_dir, "gas_monthly", gas[gas["month"] != "2003-02-01"])

    (text,) = alerts(build_lakehouse(settings, warehouse), warehouse)

    assert "no gold table" in text and "last good load" not in text


def test_a_quarantined_file_stays_quarantined_on_a_rerun(data_dir, settings, warehouse):
    build_lakehouse(settings, warehouse)
    gas = read_source(data_dir, "gas_monthly")
    write_source(data_dir, "gas_monthly", gas[gas["month"] != "2003-02-01"])
    build_lakehouse(settings, warehouse)

    again = build_lakehouse(settings, warehouse)

    assert not again.passed  # an unchanged bad file is judged again, never waved through by its checksum
    assert _failed_checks(again) == {("gas_monthly", "coverage")}


def test_fixing_a_quarantined_file_rebuilds_its_gold(data_dir, settings, warehouse):
    build_lakehouse(settings, warehouse)
    good_gas = read_source(data_dir, "gas_monthly")
    write_source(data_dir, "gas_monthly", good_gas[good_gas["month"] != "2003-02-01"])
    build_lakehouse(settings, warehouse)

    write_source(data_dir, "gas_monthly", good_gas)
    fixed = build_lakehouse(settings, warehouse)

    assert fixed.passed
    assert "fct_sendout_daily" in fixed.gold_tables


def test_a_truncated_file_fails_the_row_count_against_history(data_dir, settings, warehouse):
    build_lakehouse(settings, warehouse)
    sensors = read_source(data_dir, "sensor_readings")
    write_source(data_dir, "sensor_readings", sensors.iloc[: len(sensors) // 3])

    bad = build_lakehouse(settings, warehouse)

    assert _failed_checks(bad) == {("sensor_readings", "row_count")}


def test_a_first_build_that_fails_leaves_no_gold(data_dir, settings, warehouse):
    gas = read_source(data_dir, "gas_monthly")
    write_source(data_dir, "gas_monthly", gas[gas["month"] != "2003-02-01"])

    bad = build_lakehouse(settings, warehouse)

    assert not bad.passed
    assert not warehouse.has_table("fct_gas_monthly") and not warehouse.has_table("fct_sendout_daily")


def test_required_nulls_fail_the_gate(data_dir, settings, warehouse):
    sensors = read_source(data_dir, "sensor_readings")
    sensors.loc[sensors.sample(frac=0.03, random_state=2).index, "cycle"] = ""
    write_source(data_dir, "sensor_readings", sensors)

    bad = build_lakehouse(settings, warehouse)

    assert ("sensor_readings", "required_nulls") in _failed_checks(bad)


# --- Perturbation and node ---------------------------------------------------------------------------


def test_a_colder_winter_day_raises_hdd_and_shifts_the_derived_send_out(real_only_dir, warehouse):
    settings = Settings(data_dir=real_only_dir)
    build_lakehouse(settings, warehouse)
    before = warehouse.query("SELECT * FROM fct_sendout_daily WHERE sector = 'residential'")

    weather = read_source(real_only_dir, "weather_daily")
    day = weather["date"] == "2000-01-15"
    weather.loc[day, ["tmax_f", "tmin_f"]] = ["5", "-10"]
    write_source(real_only_dir, "weather_daily", weather)
    build_lakehouse(settings, warehouse)

    after = warehouse.query("SELECT * FROM fct_sendout_daily WHERE sector = 'residential'")
    cold = after["date"].astype(str) == "2000-01-15"
    assert after.loc[cold, "mmcf"].iloc[0] > before.loc[cold, "mmcf"].iloc[0]
    month = pd.to_datetime(after["date"]).dt.strftime("%Y-%m") == "2000-01"
    # The published month total still holds; only its split across days moved.
    assert after.loc[month, "mmcf"].sum() == pytest.approx(before.loc[month, "mmcf"].sum())


def test_the_node_sets_build_and_passed(settings, warehouse):
    registry = NodeRegistry()
    register(registry)
    description = registry.find("lakehouse.build")
    run = RunContext(settings, warehouse, run_id="r1", graph_name="g")
    run.start()

    outputs = run_node(description, run)

    assert isinstance(outputs["build"], LakehouseBuild)
    assert outputs["passed"] is True
    assert warehouse.query("SELECT count(*) AS n FROM art_quality_checks")["n"].iloc[0] == len(outputs["build"].checks)


def test_the_node_reports_a_failed_gate(data_dir, settings, warehouse):
    gas = read_source(data_dir, "gas_monthly")
    write_source(data_dir, "gas_monthly", gas[gas["month"] != "2003-02-01"])
    registry = NodeRegistry()
    register(registry)
    run = RunContext(settings, warehouse, run_id="r1", graph_name="g")
    run.start()

    outputs = run_node(registry.find("lakehouse.build"), run)

    assert outputs["passed"] is False


# --- Speed --------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_a_few_hundred_thousand_rows_build_well_inside_the_time_budget(data_dir, settings, warehouse):
    n_rows, cycles_per_unit = 360_000, 200
    rng = np.random.default_rng(0)
    columns = SOURCES_BY_NAME["sensor_readings"].columns
    big = pd.DataFrame(rng.normal(size=(n_rows, len(columns) - 3)), columns=list(columns[3:]))
    big.insert(0, "cycle", np.arange(n_rows) % cycles_per_unit + 1)
    big.insert(0, "unit_id", (np.arange(n_rows) // cycles_per_unit).astype(str))
    big.insert(0, "fleet", "history")
    write_source(data_dir, "sensor_readings", big)

    with stopwatch() as timing:
        build = build_lakehouse(settings, warehouse)

    assert build.passed, build.checks[~build.checks["passed"]]
    assert _count(warehouse, "fct_sensor_readings") == n_rows
    # Wall time, unlike most budgets: DuckDB builds on several threads, so CPU time grows with the core
    # count. The build took 3 s when this was written, which leaves this budget room for a loaded machine.
    assert timing.wall_seconds < 20


def test_the_funnel_rate_counts_only_enrolments_by_customers_shown_the_offer(warehouse):
    # The utility keeps some customers out of every offer; they still enrol on their own, without a view.
    warehouse.replace("dim_offer", pd.DataFrame({"offer_id": ["O1"], "category": ["thermostat"]}))
    warehouse.replace("fct_interactions", pd.DataFrame({
        "customer_id": ["shown", "shown", "shown", "other", "holdout"],
        "offer_id": ["O1"] * 5,
        "event": ["view", "click", "enroll", "view", "enroll"],
        "ts": ["2026-01-01 00:00:00"] * 5,
    }))
    build_mart(warehouse, next(spec for spec in MART_SPECS if spec.name == "metric_offer_funnel"))

    funnel = warehouse.query("SELECT * FROM metric_offer_funnel").iloc[0]
    assert (funnel["views"], funnel["enrolls"]) == (2, 2)
    assert funnel["enroll_rate"] == pytest.approx(0.5)  # one of two viewers enrolled; the holdout enrolment is not
