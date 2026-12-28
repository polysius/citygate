"""Row cap, timeout and the rolled-back transaction behind the guard."""

from __future__ import annotations

import time

import pytest

from citygate.agent import Agent
from citygate.agent.executor import QueryError, run_query
from citygate.core.warehouse import Warehouse
from tests.agent.fakes import ScriptedLLM


def test_row_cap_truncates_large_results(agent_warehouse):
    result = run_query(agent_warehouse, "SELECT date FROM fct_weather_daily", row_cap=5)
    assert len(result.rows) == 5
    assert result.truncated


def test_small_results_are_not_marked_truncated(agent_warehouse):
    result = run_query(agent_warehouse, "SELECT date FROM fct_weather_daily LIMIT 3", row_cap=5)
    assert len(result.rows) == 3
    assert not result.truncated
    assert result.columns == ("date",)


def test_a_runaway_query_is_interrupted_at_the_timeout(agent_warehouse):
    # Called without the guard on purpose: range() is a table function the guard would reject.
    started = time.perf_counter()
    with pytest.raises(QueryError, match="timed out"):
        run_query(agent_warehouse, "SELECT count(*) FROM range(1000000) a, range(1000000) b", timeout_s=0.2)
    # Wall time, because the timeout under test is in wall time. The run takes 0.2 s, so 5 s leaves room for load.
    assert time.perf_counter() - started < 5


def test_the_warehouse_still_works_after_a_timeout(agent_warehouse):
    with pytest.raises(QueryError):
        run_query(agent_warehouse, "SELECT count(*) FROM range(1000000) a, range(1000000) b", timeout_s=0.2)
    assert run_query(agent_warehouse, "SELECT count(*) FROM dim_asset").rows == ((15,),)


def test_database_errors_become_readable_messages(agent_warehouse):
    with pytest.raises(QueryError, match="not_a_column"):
        run_query(agent_warehouse, "SELECT not_a_column FROM dim_asset")


def test_a_write_that_reaches_the_executor_is_rolled_back(agent_warehouse):
    # The guard rejects this SQL first. This checks the second layer on its own.
    run_query(agent_warehouse, "DELETE FROM dim_asset")
    assert agent_warehouse.query("SELECT count(*) AS n FROM dim_asset")["n"][0] == 15


# The SQL guard refuses all of these; they go straight to the connection to show it is not the only barrier.
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM read_text('/etc/hostname')",
        "COPY dim_asset TO '{tmp}/stolen.csv'",
        "ATTACH '{tmp}/other.db'",
        "SET enable_external_access = true",
    ],
)
def test_the_agents_connection_cannot_reach_files_even_without_the_guard(agent_warehouse, tmp_path, sql):
    Agent(agent_warehouse, ScriptedLLM("SELECT 1"))

    with pytest.raises(QueryError, match=r"disabled|locked"):
        run_query(agent_warehouse, sql.format(tmp=tmp_path))
    assert list(tmp_path.glob("stolen.csv")) == []


def test_several_agents_can_share_a_warehouse_file(tmp_path, agent_warehouse):
    path = tmp_path / "shared.duckdb"
    with Warehouse(path) as writer:
        writer.replace("dim_asset", agent_warehouse.query("SELECT * FROM dim_asset"))

    with Warehouse(path, read_only=True) as first, Warehouse(path, read_only=True) as second:
        for warehouse in (first, second):
            Agent(warehouse, ScriptedLLM("SELECT 1"))
        assert run_query(second, "SELECT count(*) FROM dim_asset").rows == ((15,),)
