"""The CLI fails with a plain message, not a traceback, on the mistakes a new user makes first."""

import shutil
from pathlib import Path

import pytest

from citygate import cli, results
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse

REAL_DIR = Settings.from_env().real_dir


@pytest.fixture
def fresh_data(tmp_path, monkeypatch):
    """A data folder with only the committed real data, as after a fresh clone."""
    shutil.copytree(REAL_DIR, tmp_path / "real")
    monkeypatch.setenv("CITYGATE_DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("argv", [["ask", "which month peaks?"], ["learn"]])
def test_commands_that_read_a_run_ask_for_one_first(fresh_data, capsys, argv):
    assert cli.main(argv) == 1
    assert "run `citygate demo` first" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("assignment", "message"),
    [("no_such_variable=1", "unknown variable"), ("storm_surge_m=abc", "is not a float")],
)
def test_a_bad_what_if_variable_is_a_usage_error(fresh_data, capsys, assignment, message):
    assert cli.main(["run", "--set", assignment]) == 2
    assert message in capsys.readouterr().out


def test_a_run_stopped_by_the_quality_gate_fails(fresh_data, capsys):
    monthly = fresh_data / "real" / "ma_gas_monthly.csv"
    lines = monthly.read_text().splitlines(keepends=True)
    monthly.write_text("".join(line for line in lines if not line.startswith("2015-03")))

    assert cli.main(["run"]) == 1

    output = " ".join(capsys.readouterr().out.split())  # the console wraps long lines
    assert "QUALITY ALERT: source gas_monthly" in output
    assert "Quality gate failed" in output
    with Warehouse(Settings.from_env().warehouse_path, read_only=True) as warehouse:
        assert warehouse.query("SELECT status FROM runs")["status"].tolist() == ["failed"]


def test_results_writes_the_named_file_from_the_real_data(fresh_data, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr("citygate.results.write_results", lambda *args: calls.append(args))

    assert cli.main(["results", "--out", "somewhere.md", "--data-dir", "runs"]) == 0

    assert calls == [(Path("somewhere.md"), Path("runs"), fresh_data / "real")]
    assert "wrote somewhere.md" in capsys.readouterr().out


def test_results_reports_a_failed_run(fresh_data, monkeypatch, capsys):
    def fail(*args):
        raise results.ResultsError("the baseline run failed: gate")

    monkeypatch.setattr("citygate.results.write_results", fail)

    assert cli.main(["results"]) == 1
    assert "the baseline run failed: gate" in capsys.readouterr().out
