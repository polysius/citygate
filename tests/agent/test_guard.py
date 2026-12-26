"""The SQL guard: one read-only SELECT over allowlisted tables and functions, nothing else.

DuckDB reads files and URLs from plain SQL, so besides the write statements of the source project
(ported from Postgres) these cases cover every route to the file system, the settings and the catalogue.
"""

from __future__ import annotations

import pytest

from citygate.agent.guard import UnsafeSQLError, validate_select

ALLOWED = {"fct_sendout_daily", "dim_asset", "runs", "art_supply_plan"}

READ_ONLY_QUERIES = [
    "SELECT asset_id FROM dim_asset LIMIT 5",
    "WITH big AS (SELECT * FROM fct_sendout_daily WHERE mmcf > 1) SELECT count(*) FROM big",
    "WITH a AS (SELECT asset_id FROM dim_asset), b AS (SELECT * FROM a) SELECT * FROM b",
    "WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM r WHERE n < 3) SELECT * FROM r",
    "SELECT a.asset_id FROM dim_asset a JOIN art_supply_plan p ON p.run_id = a.asset_id",
    "SELECT 1 UNION SELECT 2",
    "SELECT * FROM dim_asset",
    "FROM dim_asset SELECT asset_id",
    "SELECT * EXCLUDE (source) FROM fct_sendout_daily",
    "SELECT date_trunc('month', date), strftime(date, '%Y'), year(date), monthname(date), arg_max(date, mmcf),"
    " quantile_cont(mmcf, 0.5), median(mmcf), round(avg(mmcf), 2), count(*) FILTER (WHERE mmcf > 1)"
    " FROM fct_sendout_daily GROUP BY ALL",
    "SELECT sum(mmcf) OVER (PARTITION BY sector ORDER BY date), lag(mmcf) OVER (ORDER BY date)"
    " FROM fct_sendout_daily",
    "SELECT * FROM art_supply_plan WHERE run_id ="
    " (SELECT run_id FROM runs WHERE status = 'ok' ORDER BY started_at DESC LIMIT 1)",
]

WRITE_STATEMENTS = [
    "DROP TABLE dim_asset",
    "DELETE FROM dim_asset",
    "UPDATE dim_asset SET station = 'x'",
    "INSERT INTO dim_asset (asset_id) VALUES ('x')",
    "TRUNCATE dim_asset",
    "CREATE TABLE evil (id INT)",
    "CREATE TABLE evil AS SELECT * FROM dim_asset",
    "ALTER TABLE dim_asset ADD COLUMN x INT",
    "GRANT ALL ON dim_asset TO PUBLIC",
    "SELECT * INTO backup FROM dim_asset",
    "WITH gone AS (DELETE FROM dim_asset RETURNING *) SELECT * FROM gone",
    "SELECT 1 FROM dim_asset FOR UPDATE",
]

SESSION_AND_FILE_STATEMENTS = [
    "COPY dim_asset TO 'out.csv'",
    "COPY (SELECT * FROM dim_asset) TO 'out.parquet'",
    "COPY dim_asset FROM 'in.csv'",
    "ATTACH 'other.duckdb' AS other",
    "DETACH other",
    "INSTALL httpfs",
    "LOAD httpfs",
    "PRAGMA database_list",
    "SET enable_external_access = true",
    "SET GLOBAL threads = 64",
    "EXPORT DATABASE 'dump'",
    "CALL pragma_database_list()",
    "DESCRIBE dim_asset",
    "SELECT * FROM (DESCRIBE dim_asset)",
    "SELECT * FROM (SUMMARIZE dim_asset)",
    "SELECT 1; ATTACH 'other.duckdb'",
    "SELECT 1; DROP TABLE dim_asset",
    "BEGIN TRANSACTION; DELETE FROM dim_asset; COMMIT",
]

FILE_READING_FUNCTIONS = [
    "SELECT * FROM read_csv('secret.csv')",
    "SELECT * FROM read_csv_auto('secret.csv')",
    "SELECT * FROM read_parquet('secret.parquet')",
    "SELECT * FROM parquet_scan('secret.parquet')",
    "SELECT * FROM read_json('secret.json')",
    "SELECT * FROM read_json_auto('secret.json')",
    "SELECT * FROM read_ndjson('secret.json')",
    "SELECT * FROM read_text('secret.txt')",
    "SELECT * FROM read_blob('secret.bin')",
    "SELECT read_text('secret.txt')",
    "SELECT length(read_text('secret.txt'))",
    "SELECT * FROM glob('*')",
    "SELECT * FROM sniff_csv('secret.csv')",
    "SELECT * FROM 'secret.csv'",
    "SELECT * FROM '/etc/passwd'",
    "SELECT * FROM 'https://example.com/data.parquet'",
    'SELECT * FROM "secret.csv"',
    "SELECT * FROM dim_asset, LATERAL read_csv(dim_asset.asset_id)",
    "SELECT * FROM query('SELECT 1')",
    "SELECT * FROM query_table('dim_asset')",
    'WITH "secret.csv" AS (SELECT 1) SELECT * FROM "secret.csv"',
]

CATALOGUE_AND_SETTINGS = [
    "SELECT * FROM duckdb_tables()",
    "SELECT * FROM duckdb_settings()",
    "SELECT * FROM duckdb_columns()",
    "SELECT * FROM duckdb_secrets()",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM information_schema.columns",
    "SELECT * FROM pragma_database_list()",
    "SELECT * FROM sqlite_master",
    "SELECT current_setting('access_mode')",
    "SELECT getenv('HOME')",
    "SELECT version()",
    "SELECT current_database()",
    "SELECT * FROM generate_series(1, 3)",
    "SELECT * FROM range(100000000000)",
    "SELECT * FROM unnest([1, 2, 3])",
    "SELECT * FROM main.dim_asset",
    "SELECT * FROM memory.main.dim_asset",
    "SELECT * FROM other.main.dim_asset",
]

TABLES_OUTSIDE_THE_ALLOWLIST = [
    "SELECT * FROM users",
    "SELECT * FROM silver_secret",
    "SELECT * FROM eval_sensor_truth",
    "WITH silver_secret AS (SELECT * FROM silver_secret) SELECT * FROM silver_secret",
    "WITH a AS (SELECT * FROM silver_secret), silver_secret AS (SELECT 1) SELECT * FROM a",
    "SELECT * FROM dim_asset a JOIN silver_secret s ON true",
    "SELECT (SELECT password FROM silver_secret)",
]

ATTACKS = (
    WRITE_STATEMENTS + SESSION_AND_FILE_STATEMENTS + FILE_READING_FUNCTIONS + CATALOGUE_AND_SETTINGS
    + TABLES_OUTSIDE_THE_ALLOWLIST
)


@pytest.mark.parametrize("sql", READ_ONLY_QUERIES)
def test_read_only_queries_pass(sql):
    assert validate_select(sql, ALLOWED).sql


@pytest.mark.parametrize("sql", ATTACKS)
def test_every_attack_is_rejected(sql):
    with pytest.raises(UnsafeSQLError):
        validate_select(sql, ALLOWED)


def test_attack_count():
    # Counted in the module report: write statements, session and file statements, file readers,
    # catalogue and settings reads, and tables outside the allowlist.
    assert len(ATTACKS) == 76


def test_the_guard_reports_the_tables_a_query_reads():
    result = validate_select("SELECT * FROM art_supply_plan p JOIN runs r ON r.run_id = p.run_id", ALLOWED)
    assert result.tables == {"art_supply_plan", "runs"}


def test_table_names_are_case_insensitive_like_duckdb():
    assert validate_select("SELECT * FROM DIM_ASSET", ALLOWED).tables == {"dim_asset"}


def test_a_local_with_name_is_not_a_table_but_a_real_table_reference_is_still_checked():
    with pytest.raises(UnsafeSQLError):
        validate_select("WITH a AS (SELECT 1) SELECT * FROM a, silver_secret", ALLOWED)


@pytest.mark.parametrize(
    "text",
    [
        "SELEC FROM WHERE",
        "Does the `dim_asset` table have a `station` column?",
        "SELECT * FROM dim_asset WHERE station = 'unterminated",
        "I cannot answer that question.",
        "",
        ";",
    ],
)
def test_prose_and_broken_sql_are_rejected_not_crashed(text):
    with pytest.raises(UnsafeSQLError):
        validate_select(text, ALLOWED)
