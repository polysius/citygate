"""The HTTP API over a small warehouse of two runs (see tests/console/small_run.py)."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from citygate.agent.guardrails import DEFAULT_MAX_CALLS, MAX_QUESTION_CHARS
from citygate.agent.llm import OFFLINE_MODE
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.serve.app import create_app
from tests.console.small_run import (
    BRIEF_HTML,
    NEW,
    OLD,
    add_failed_run,
    add_plan_changes,
    add_trended_scenarios,
    move_to_another_graph,
)


@pytest.fixture
def client(small_settings):
    return TestClient(create_app(small_settings))


@pytest.fixture
def empty_client(tmp_path):
    """A server started before any run has created the warehouse."""
    return TestClient(create_app(Settings(data_dir=tmp_path)))


def test_before_any_run_every_run_route_says_to_run_the_demo(empty_client):
    for path in (
        "/runs/latest",
        "/plan",
        "/capacity",
        "/forecast",
        "/recommendations/c-1",
        "/lineage/x",
        "/brief/latest",
    ):
        response = empty_client.get(path)
        assert response.status_code == 404, path
        assert "citygate demo" in response.json()["detail"]
    assert empty_client.post("/ask", json={"question": "anything"}).status_code == 404
    assert empty_client.get("/runs").json() == []
    assert empty_client.get("/health").json() == {"status": "ok", "mode": "offline", "latest_run_id": None}


def test_the_latest_run_is_the_newest_successful_one(small_settings):
    add_failed_run(small_settings)
    client = TestClient(create_app(small_settings))
    assert client.get("/runs/latest").json()["run_id"] == NEW
    assert client.get("/health").json()["latest_run_id"] == NEW
    assert [run["run_id"] for run in client.get("/runs").json()] == ["run-failed", NEW, OLD]


def test_run_id_reads_an_older_run_and_an_unknown_run_is_a_404(client):
    nominations = lambda run: [m["nomination_mmcf"] for m in client.get("/plan", params=run).json()["months"]]  # noqa: E731
    assert nominations({}) == [200.0, 600.0, 400.0]
    assert nominations({"run_id": OLD}) == [100.0, 300.0, 200.0]
    missing = client.get("/plan", params={"run_id": "nope"})
    assert missing.status_code == 404
    assert "nope" in missing.json()["detail"]


def test_plan_lists_months_peaking_months_strategies_and_program_reduction(client):
    plan = client.get("/plan").json()
    assert [m["month"] for m in plan["months"]] == ["2027-01-01", "2027-02-01", "2027-03-01"]
    assert plan["peaking_months"] == ["2027-02-01"]
    assert [m["expected_storage_withdrawn_mmcf"] for m in plan["months"]] == [0.0, 30.0, 10.0]
    assert plan["months"][1]["expected_unserved_mmcf"] == 2.0
    assert [s["strategy"] for s in plan["strategies"]] == ["optimised", "rule_of_thumb"]
    assert plan["program_reduction_mmcf"] == 12.0  # (1 + 2 + 3) * 2 for the latest run


def test_plan_prices_flood_risk_and_lists_the_surge_states(client):
    plan = client.get("/plan").json()
    assert plan["flood_risk_premium_musd"] == 0.5
    assert plan["strategies"][0]["expected_cost_without_flood_risk_musd"] == 19.5
    assert plan["surge_states"][1] == {
        "surge_m": 3.0,
        "probability": 0.1,
        "pipeline_lost": 0.0,
        "peaking_lost": 0.6,
        "storage_lost": 0.0,
        "expected_cost_musd": 30.0,
        "served_fraction": 0.98,
        "ceiling_served_fraction": 0.97,
    }


def test_plan_sets_each_worst_case_beside_the_capacity_ceiling(client):
    plan = client.get("/plan").json()
    worst_cases = [(s["lowest_served_fraction"], s["worst_case_is_capacity_limit"]) for s in plan["strategies"]]
    assert worst_cases == [(0.97, True), (0.95, False)]
    assert plan["capacity_ceiling"] == {
        "service_target": 0.98,
        "lowest_served_fraction": 0.97,
        "shortfall_mmcf": pytest.approx(2.0),
        "limits": ["pipeline", "peaking"],
    }
    assert len(plan["capacity_bound_cases"]) == 4
    assert plan["capacity_bound_cases"][1] == {
        "weather_year": 2015,
        "surge_m": 3.0,
        "served_fraction": 0.97,
        "capacity_bound_served_fraction": 0.97,
        "capacity_bound_unserved_mmcf": 6.0,
        "capacity_bound_limits": ["pipeline", "peaking"],
    }


def test_plan_lists_the_value_of_protecting_each_flooded_site(client):
    protection = client.get("/plan").json()["site_protection"]
    assert [row["asset_id"] for row in protection] == ["LNG-A", "LNG-B", "every site"]
    assert protection[0] == {
        "asset_id": "LNG-A",
        "resource": "peaking",
        "protected_cost_musd": 19.6,
        "value_musd": 0.4,
        "lowest_served_fraction": 0.9882,
    }
    assert protection[2]["resource"] is None


def test_plan_says_what_meeting_the_service_target_costs_under_each_protection(client):
    study = client.get("/plan").json()["service_target"]
    assert [row["asset_id"] for row in study] == ["no site", "LNG-A", "LNG-B", "every site"]
    assert study[0] == {
        "asset_id": "no site",
        "status": "ceiling_short",
        "ceiling_served_fraction": 0.97,
        "expected_cost_musd": None,
        "added_cost_musd": None,
        "protection_value_musd": None,
        "lowest_served_fraction": None,
        "nominated_mmcf": None,
        "peaking_months": None,
        "overhaul_months": None,
        "relative_gap": None,
    }
    assert study[1]["added_cost_musd"] == -0.4
    assert study[1]["peaking_months"] == ["2027-02"]
    assert study[3]["peaking_months"] == []


def test_plan_passes_through_a_status_and_column_it_does_not_know(small_settings):
    with Warehouse(small_settings.warehouse_path) as warehouse:
        warehouse.execute("ALTER TABLE art_service_target ADD COLUMN relative_gap DOUBLE")
        warehouse.execute("UPDATE art_service_target SET status = 'solver could not tell' WHERE asset_id = 'no site'")
    study = TestClient(create_app(small_settings)).get("/plan").json()["service_target"]
    assert study[0]["status"] == "solver could not tell"
    assert study[0]["relative_gap"] is None


def test_plan_compares_planning_for_every_weather_year_with_an_average_winter_and_foresight(client):
    compared = client.get("/plan").json()["weather_information"]
    assert [row["plan"] for row in compared] == ["optimised", "mean_weather", "perfect_weather_foresight"]
    assert compared[1] == {
        "plan": "mean_weather",
        "expected_cost_musd": 21.5,
        "lowest_served_fraction": 0.95,
        "nominated_mmcf": 1100.0,
        "peaking_months": [],
        "overhaul_months": ["CS-B 2027-03"],
        "relative_gap": None,
    }
    assert compared[2]["peaking_months"] is None
    assert client.get("/plan", params={"run_id": OLD}).json()["weather_information"] == []


def test_plan_says_whether_the_weather_years_were_trended_and_by_how_much(small_settings):
    add_trended_scenarios(small_settings, NEW, 0.05)
    client = TestClient(create_app(small_settings))
    trend = lambda params: (  # noqa: E731
        (plan := client.get("/plan", params=params).json())["trended_weather_years"], plan["trend_f_per_year"]
    )
    assert trend({}) == (True, 0.05)
    assert trend({"run_id": OLD}) == (False, None)


def test_plan_gives_each_strategys_figures_on_the_reference_years(client):
    figures = lambda params: [  # noqa: E731
        (s["reference_expected_cost_musd"], s["reference_lowest_served_fraction"])
        for s in client.get("/plan", params=params).json()["strategies"]
    ]
    assert figures({}) == [(21.0, 0.96), (25.0, 0.94)]
    assert figures({"run_id": OLD}) == [(None, None), (None, None)]


def test_plan_of_a_run_from_before_the_ceilings_returns_none_for_them(client):
    plan = client.get("/plan", params={"run_id": OLD}).json()
    assert {s["lowest_served_fraction"] for s in plan["strategies"]} == {None}
    assert {s["worst_case_is_capacity_limit"] for s in plan["strategies"]} == {None}
    assert {s["ceiling_served_fraction"] for s in plan["surge_states"]} == {None}
    assert plan["capacity_ceiling"] is None
    assert plan["capacity_bound_cases"] == []
    assert plan["site_protection"] == []
    assert plan["service_target"] == []


def test_forecast_gives_each_models_month_ahead_scores_and_none_for_an_older_run(client):
    scores = lambda params: [  # noqa: E731
        (r["model"], r["month_ahead_mape"], r["month_ahead_bias"])
        for r in client.get("/forecast", params=params).json()["backtest"]
    ]
    assert scores({}) == [("gbm", 0.05, 0.02), ("seasonal_naive", 0.12, -0.04)]
    assert scores({"run_id": OLD}) == [("gbm", None, None), ("seasonal_naive", None, None)]


def test_plan_lists_the_month_chosen_for_each_overhaul(client):
    assert client.get("/plan").json()["maintenance"] == [{
        "asset_id": "CS-B",
        "earliest_month": "2027-01-01",
        "latest_month": "2027-03-01",
        "rule_month": "2027-03-01",
        "chosen_month": "2027-02-01",
        "kept_usual_date": False,
    }]
    older = client.get("/plan", params={"run_id": OLD}).json()["maintenance"]
    assert older[0]["chosen_month"] == "2027-01-01"
    assert older[0]["kept_usual_date"] is None  # written before the plan recorded it


def test_capacity_sums_derates_by_asset_and_reason(client):
    capacity = client.get("/capacity").json()
    derates = {(d["asset_id"], d["reason"]): d["lost"] for d in capacity["derates"]}
    assert derates == {("CS-A", "anomaly_alert"): 0.1, ("CS-A", "overhaul"): 0.2, ("CS-B", "overhaul"): 0.5}
    assert capacity["by_month"][1]["pipeline"] == 0.8


def test_forecast_returns_points_and_backtest_with_missing_numbers_as_null(client):
    forecast = client.get("/forecast").json()
    assert forecast["champion"] == "gbm"
    assert [p["step"] for p in forecast["points"]] == [1, 2, 3, 4]
    assert forecast["points"][2]["lower_95"] is None
    assert forecast["backtest"][0]["model"] == "gbm"
    assert forecast["backtest"][1]["coverage_80"] is None


def test_recommendations_are_ranked_for_one_customer(client):
    offers = client.get("/recommendations/c-1").json()["offers"]
    assert [(o["rank"], o["offer_id"]) for o in offers] == [(1, "o-1"), (2, "o-2")]
    assert client.get("/recommendations/nobody").status_code == 404


def test_lineage_walks_upstream_from_an_artifact(client):
    upstream = client.get(f"/lineage/{NEW}-brief").json()["upstream"]
    assert [(u["kind"], u["depth"]) for u in upstream] == [
        ("SupplyPlan", 1),
        ("Forecast", 2),
        ("LakehouseBuild", 2),
    ]


def test_lineage_of_an_older_runs_artifact_points_to_its_run(client):
    response = client.get(f"/lineage/{OLD}-brief")
    assert response.status_code == 404
    assert f"?run_id={OLD}" in response.json()["detail"]
    assert client.get(f"/lineage/{OLD}-brief", params={"run_id": OLD}).status_code == 200


def test_ask_answers_offline_and_says_which_mode_answered(client):
    response = client.post("/ask", json={"question": "Which month of the plan has the highest nomination?"})
    body = response.json()
    assert response.status_code == 200
    assert (body["live"], body["mode"], body["status"]) == (False, OFFLINE_MODE, "answered")
    assert body["rows"] == [["2027-02-01", 600.0]]
    assert "art_supply_plan" in body["sql"]


def test_ask_refuses_an_off_topic_question_with_a_200(client):
    body = client.post("/ask", json={"question": "Tell me a joke about penguins"}).json()
    assert body["status"] == "refused"
    assert body["text"]


def test_ask_limits_each_client_address_across_requests(small_settings):
    app = create_app(small_settings)
    first = TestClient(app, client=("10.0.0.1", 5000))
    ask = lambda client: client.post("/ask", json={"question": "Tell me a joke"}).json()["status"]  # noqa: E731

    assert [ask(first) for _ in range(DEFAULT_MAX_CALLS)] == ["refused"] * DEFAULT_MAX_CALLS
    assert ask(first) == "rate_limited"
    assert ask(TestClient(app, client=("10.0.0.2", 5000))) == "refused"


def test_ask_accepts_no_longer_a_question_than_the_guardrails_do(client):
    longest = "joke " * (MAX_QUESTION_CHARS // 5)
    assert client.post("/ask", json={"question": longest}).json()["status"] == "refused"
    assert client.post("/ask", json={"question": longest + "x"}).status_code == 422


def test_the_server_reports_live_mode_only_when_started_with_it(small_settings):
    assert TestClient(create_app(small_settings, live=True)).get("/health").json()["mode"] == "live"


def test_brief_latest_returns_the_brief_html(client):
    response = client.get("/brief/latest")
    assert response.headers["content-type"].startswith("text/html")
    assert response.text == BRIEF_HTML
    assert client.get("/brief/latest", params={"run_id": OLD}).status_code == 404  # that run's file is gone


# --- /inspect: the vision app mounted over the warehouse's defect library ----------------------------


def _photo(path) -> bytes:
    return path.read_bytes()


def test_a_library_photo_finds_its_own_defect_class_first(client, small_settings):
    folder = small_settings.data_dir / "synthetic" / "vision" / "images"
    assert client.get("/inspect/health").json() == {"status": "ok", "gallery_size": 6}
    for label in ("clean", "crack"):
        response = client.post(
            "/inspect/search", params={"k": 3}, files={"file": ("p.png", _photo(folder / f"lib-{label}-1.png"))}
        )
        matches = response.json()["matches"]
        assert response.status_code == 200
        assert [m["label"] for m in matches] == [label] * 3


class FakeSearcher:
    gallery_size = 1

    def search(self, image, k):
        return []


def test_inspect_upload_limits_still_apply(small_settings):
    client = TestClient(create_app(small_settings, searcher=FakeSearcher()))

    too_big = client.post("/inspect/search", files={"file": ("p.png", b"x" * (11 * 1024 * 1024))})
    assert too_big.status_code == 413

    not_an_image = client.post("/inspect/search", files={"file": ("p.png", b"not an image")})
    assert not_an_image.status_code == 400

    buffer = io.BytesIO()
    Image.new("RGB", (4000, 10)).save(buffer, "PNG")  # long side more than 100 times the short side
    assert client.post("/inspect/search", files={"file": ("p.png", buffer.getvalue())}).status_code == 400


def test_inspect_without_a_library_is_a_404(empty_client):
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buffer, "PNG")
    response = empty_client.post("/inspect/search", files={"file": ("p.png", buffer.getvalue())})
    assert response.status_code == 404


def test_plan_lists_how_far_each_assumption_has_to_move_to_meet_the_service_target(client):
    moves = client.get("/plan").json()["break_even"]
    assert [row["input"] for row in moves] == ["Demand level", "Pipeline capacity", "Storage capacity"]
    assert moves[1] == {
        "input": "Pipeline capacity",
        "source": "synthetic",
        "direction": "up",
        "ceiling_move": 0.003,
        "plan_move": 0.003,
        "cost_musd": 20.3,
        "added_cost_musd": 0.3,
        "relative_gap": 0.0,
        "status": "found",
    }
    assert moves[2]["plan_move"] is None
    assert client.get("/plan", params={"run_id": OLD}).json()["break_even"] == []


def test_plan_of_the_first_run_has_nothing_since_a_previous_one(client):
    assert client.get("/plan", params={"run_id": OLD}).json()["since_previous"] is None


def test_plan_says_what_moved_since_the_previous_run(small_settings):
    add_plan_changes(small_settings)
    changes = TestClient(create_app(small_settings)).get("/plan").json()["since_previous"]
    assert changes == {
        "previous_run_id": OLD,
        "moved_months": [
            {"month": "2027-01-01", "before_mmcf": 100.0, "after_mmcf": 200.0},
            {"month": "2027-02-01", "before_mmcf": 300.0, "after_mmcf": 600.0},
            {"month": "2027-03-01", "before_mmcf": 200.0, "after_mmcf": 400.0},
        ],
        "peaking_months_added": ["2027-03-01"],
        "peaking_months_dropped": [],
        "moved_overhauls": [{"asset_id": "CS-B", "before_month": "2027-01-01", "after_month": "2027-02-01"}],
        "cost_on_held_out_weather": False,
        "expected_cost_musd": {"before": 10.0, "after": 20.0, "change": 10.0},
        "lowest_served_fraction": {"before": 0.97, "after": 0.97, "change": 0.0},
    }


def test_plan_does_not_compare_with_a_run_of_another_graph(small_settings):
    move_to_another_graph(small_settings, OLD)
    assert TestClient(create_app(small_settings)).get("/plan").json()["since_previous"] is None


def test_plan_gives_null_for_a_cost_the_previous_run_did_not_store(small_settings):
    add_plan_changes(small_settings)
    with Warehouse(small_settings.warehouse_path) as warehouse:
        warehouse.execute("DELETE FROM art_plan_strategy_outcomes WHERE run_id = ?", [OLD])
    changes = TestClient(create_app(small_settings)).get("/plan").json()["since_previous"]
    assert changes["expected_cost_musd"] == {"before": None, "after": 20.0, "change": None}
