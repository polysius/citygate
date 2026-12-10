"""A SQL answer is right when it returns the gold rows, however it names or orders them."""

from __future__ import annotations

import pytest

from citygate.academy.curriculum import SqlExercise
from citygate.academy.grading import SqlAnswer, is_correct
from citygate.academy.sql_grading import grade_sql


def exercise(gold_sql: str) -> SqlExercise:
    return SqlExercise(type="sql", id="q", prompt="p", explain="e", concepts=("sql-aggregation",), gold_sql=gold_sql)


HEATING_DAYS = exercise("SELECT count(*) AS heating_days FROM fct_weather_daily WHERE hdd65 > 0")
BY_SOURCE = exercise("SELECT source, count(*) AS months FROM fct_gas_monthly GROUP BY source")
MONTHLY_AVERAGE = exercise(
    "SELECT month(month) AS calendar_month, avg(residential_mmcf) AS avg_mmcf "
    "FROM fct_gas_monthly GROUP BY month(month)"
)
LATEST_YEARS = exercise("SELECT year, residential_customers FROM dim_customer_counts ORDER BY year DESC LIMIT 5")


def test_the_gold_answer_itself_is_correct(gold):
    assert grade_sql(HEATING_DAYS, HEATING_DAYS.gold_sql, gold)


def test_a_different_column_alias_is_correct(gold):
    assert grade_sql(HEATING_DAYS, "SELECT count(*) AS n FROM fct_weather_daily WHERE hdd65 > 0", gold)
    assert grade_sql(HEATING_DAYS, "select count(*) from fct_weather_daily where hdd65 > 0", gold)


def test_a_different_formula_for_the_same_number_is_correct(gold):
    learner = "SELECT count(hdd65) FROM fct_weather_daily WHERE hdd65 > 0"
    assert grade_sql(HEATING_DAYS, learner, gold)


def test_swapped_columns_are_correct(gold):
    learner = "SELECT count(*) AS months, source FROM fct_gas_monthly GROUP BY source"
    assert grade_sql(BY_SOURCE, learner, gold)


def test_a_different_row_order_is_correct_when_the_gold_does_not_sort(gold):
    learner = "SELECT source, count(*) FROM fct_gas_monthly GROUP BY source ORDER BY source DESC"
    assert grade_sql(BY_SOURCE, learner, gold)


def test_an_average_computed_another_way_is_correct(gold):
    learner = (
        "SELECT sum(residential_mmcf) / count(residential_mmcf), month(month) "
        "FROM fct_gas_monthly GROUP BY month(month) ORDER BY 2 DESC"
    )
    assert grade_sql(MONTHLY_AVERAGE, learner, gold)


def test_a_wrong_answer_is_incorrect(gold):
    assert not grade_sql(HEATING_DAYS, "SELECT count(*) FROM fct_weather_daily WHERE hdd65 > 5", gold)
    assert not grade_sql(HEATING_DAYS, "SELECT count(*) FROM fct_weather_daily", gold)
    assert not grade_sql(BY_SOURCE, "SELECT source FROM fct_gas_monthly GROUP BY source", gold)  # missing column


def test_duplicate_rows_matter(gold):
    gold_rows = exercise("SELECT source FROM dim_asset")
    assert grade_sql(gold_rows, "SELECT source FROM dim_asset", gold)
    assert not grade_sql(gold_rows, "SELECT DISTINCT source FROM dim_asset", gold)


def test_row_order_matters_when_the_gold_sorts(gold):
    assert grade_sql(LATEST_YEARS, LATEST_YEARS.gold_sql, gold)
    reversed_rows = (
        "SELECT year, residential_customers FROM "
        "(SELECT * FROM dim_customer_counts ORDER BY year DESC LIMIT 5) ORDER BY year"
    )
    assert not grade_sql(LATEST_YEARS, reversed_rows, gold)


@pytest.mark.parametrize(
    "learner",
    [
        "SELECT * FROM read_csv('secrets.csv')",
        "DROP TABLE dim_asset",
        "SELECT 1; SELECT 2",
        "SELECT * FROM silver_secret",
        "SELEC count(*) FROM",
        "",
    ],
)
def test_unsafe_or_broken_learner_sql_is_wrong_and_never_raises(gold, learner):
    assert not grade_sql(HEATING_DAYS, learner, gold)
    assert gold.has_table("dim_asset")


def test_a_query_that_fails_at_run_time_is_wrong(gold):
    assert not grade_sql(HEATING_DAYS, "SELECT count(*) FROM fct_weather_daily WHERE no_such_column > 0", gold)


def test_a_result_longer_than_the_row_cap_is_wrong(gold):
    assert not grade_sql(HEATING_DAYS, "SELECT date FROM fct_weather_daily", gold)


def test_a_broken_gold_query_is_a_curriculum_bug_and_raises(gold):
    from citygate.agent.guard import UnsafeSQLError

    with pytest.raises(UnsafeSQLError):
        grade_sql(exercise("SELECT * FROM silver_secret"), "SELECT 1", gold)
    with pytest.raises(ValueError, match="row cap"):
        grade_sql(exercise("SELECT date FROM fct_weather_daily"), "SELECT 1", gold)


def test_is_correct_routes_a_sql_answer_to_the_grader(gold):
    assert is_correct(HEATING_DAYS, SqlAnswer(HEATING_DAYS.gold_sql), gold)
    assert not is_correct(HEATING_DAYS, SqlAnswer("SELECT 0"), gold)
