"""The pure parts: thresholds, the gate over counts, the alert text and the rules tables."""

from datetime import date

import pytest

from citygate.core.catalog import SOURCES, SOURCES_BY_NAME
from citygate.lakehouse import thresholds
from citygate.lakehouse.alert import format_alert
from citygate.lakehouse.gate import BatchStats, CheckResult, evaluate_batch
from citygate.lakehouse.rules import RULES, SourceRules
from citygate.lakehouse.thresholds import Frequency, coverage_problem, expected_row_range


def test_expected_row_range_uses_the_median_of_recent_loads():
    low, high = expected_row_range([3000, 3200, 3100])
    assert low == int(3100 - 3100 * thresholds.VOLUME_TOLERANCE)
    assert high == int(3100 + 3100 * thresholds.VOLUME_TOLERANCE)


def test_expected_row_range_needs_history():
    assert expected_row_range([]) is None


def test_expected_row_range_ignores_loads_beyond_the_history_window():
    history = [100] * thresholds.HISTORY_BATCHES + [1_000_000] * 10
    assert expected_row_range(history) == expected_row_range([100])


def test_expected_row_range_leaves_room_for_a_small_source_to_grow():
    low, high = expected_row_range([8])
    assert low <= 3 and high >= 13


def test_coverage_accepts_an_unbroken_run_and_ignores_the_ends():
    assert coverage_problem([date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)], Frequency.DAILY) is None
    assert coverage_problem([2001, 2002, 2003], Frequency.YEARLY) is None


def test_coverage_names_the_missing_months():
    months = [date(2024, 1, 1), date(2024, 2, 1), date(2024, 4, 1), date(2024, 5, 1)]
    problem = coverage_problem(months, Frequency.MONTHLY)
    assert "1 monthly periods missing" in problem
    assert "2024-03" in problem


def test_coverage_across_a_year_boundary_counts_months_correctly():
    assert coverage_problem([date(2023, 12, 1), date(2024, 1, 1)], Frequency.MONTHLY) is None


def test_coverage_of_nothing_is_a_problem():
    assert coverage_problem([], Frequency.DAILY) is not None


def _stats(**overrides) -> BatchStats:
    values = {"rows": 1000, "rejects": 0, "null_counts": {}, "periods": (2001, 2002)}
    return BatchStats(**{**values, **overrides})


def _failed(checks) -> set[str]:
    return {c.name for c in checks if not c.passed}


def test_a_clean_batch_passes_every_check():
    checks = evaluate_batch(_stats(), RULES["customer_counts"], history=[1000, 1100])
    assert not _failed(checks)


def test_row_count_outside_the_historical_range_fails():
    checks = evaluate_batch(_stats(rows=300), RULES["customer_counts"], history=[1000, 1000])
    assert _failed(checks) == {"row_count"}


def test_an_empty_file_fails_even_without_history():
    assert "row_count" in _failed(evaluate_batch(_stats(rows=0), RULES["customer_counts"], history=[]))


def test_a_small_share_of_rejects_is_tolerated_and_a_large_one_is_not():
    rules = RULES["customer_counts"]
    assert not _failed(evaluate_batch(_stats(rejects=20), rules, history=[]))
    assert _failed(evaluate_batch(_stats(rejects=400), rules, history=[])) == {"reject_rate"}


def test_nulls_in_a_required_column_fail():
    stats = _stats(null_counts={"year": 50})
    assert _failed(evaluate_batch(stats, RULES["customer_counts"], history=[])) == {"required_nulls"}


def test_a_time_series_with_a_gap_fails_coverage_and_a_static_source_has_no_coverage_check():
    gap = _stats(periods=(2001, 2003))
    assert _failed(evaluate_batch(gap, RULES["customer_counts"], history=[])) == {"coverage"}
    names = {c.name for c in evaluate_batch(_stats(), RULES["offers"], history=[])}
    assert "coverage" not in names


def test_alert_names_every_failed_check_and_the_quarantine():
    checks = [
        CheckResult("row_count", True, "ok"),
        CheckResult("coverage", False, "2 daily periods missing"),
        CheckResult("reject_rate", False, "400 of 1,000 rows rejected"),
    ]
    text = format_alert("weather_daily", "b1", checks, kept_gold=["fct_weather_daily"])
    assert "weather_daily" in text and "b1" in text
    assert "failed 2 of 3 checks" in text
    assert "FAILED coverage: 2 daily periods missing" in text
    assert "FAILED reject_rate" in text
    assert "row_count" not in text
    assert "quarantined" in text
    assert "fct_weather_daily" in text and "last good load" in text


def test_alert_for_a_source_with_no_gold_does_not_claim_a_last_good_load():
    text = format_alert("weather_daily", "b1", [CheckResult("coverage", False, "gap")], kept_gold=[])
    assert "quarantined" in text
    assert "no gold table" in text and "last good load" not in text


@pytest.mark.parametrize("rules", list(RULES.values()), ids=list(RULES))
def test_rules_cover_exactly_the_catalog_columns_and_name_known_columns(rules: SourceRules):
    assert rules.columns == SOURCES_BY_NAME[rules.source].columns
    assert set(rules.required) <= set(rules.columns)
    assert set(rules.key) <= set(rules.columns)
    assert set(rules.path_columns) <= set(rules.columns)
    if rules.period_column:
        assert rules.period_column in rules.columns and rules.frequency is not None


@pytest.mark.parametrize("rules", list(RULES.values()), ids=list(RULES))
def test_reject_reasons_are_unique(rules: SourceRules):
    reasons = [r.reason for r in rules.reject_rules]
    assert len(reasons) == len(set(reasons))


def test_every_catalog_source_has_rules():
    assert {s.name for s in SOURCES} == set(RULES)
