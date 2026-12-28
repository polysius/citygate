"""Write the maintenance schedule, turbine health and inspection search, and what their errors cost."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from citygate.assets.capacity import OVERHAUL_DAYS, REPAIR_DAYS
from citygate.assets.health import FALSE_ALARM_RATE
from citygate.decision.planning import OPTIMISED, OPTIMISED_FIXED_MAINTENANCE, OUT_OF_SAMPLE_SUFFIX
from citygate.model_value import INSPECTION, TRUTH, TURBINE
from citygate.report.fmt import joined
from citygate.report.sections_maintenance import GROSS_SAVING_NOTE
from citygate.results.fmt import change_or_none, day_name, is_tie, label_of, markdown_table, month_name, served
from citygate.results.readings import Tables, strategy_cost


def maintenance_section(tables: Tables) -> str:
    schedule = tables["art_maintenance_schedule"]
    if schedule.empty:
        return "No overhaul had a choice of month in this run."
    rows = [
        [
            job.asset_id, f"{month_name(job.earliest_month)} to {month_name(job.latest_month)}",
            day_name(job.rule_start_date), month_name(job.chosen_month), "yes" if job.kept_usual_date else "no",
        ]
        for job in schedule.sort_values("asset_id").itertuples()
    ]
    table = markdown_table(["Turbine", "Window", "Usual date", "Chosen month", "On the usual dates"], rows)

    moved = int((~schedule["kept_usual_date"].astype(bool)).sum())
    fitted = strategy_cost(tables, OPTIMISED_FIXED_MAINTENANCE) - strategy_cost(tables, OPTIMISED)
    held_out = (
        strategy_cost(tables, OPTIMISED_FIXED_MAINTENANCE + OUT_OF_SAMPLE_SUFFIX)
        - strategy_cost(tables, OPTIMISED + OUT_OF_SAMPLE_SUFFIX)
    )
    return (
        f"{table}\n\nThe plan moves {moved} of {len(schedule)} overhauls off the usual dates. "
        f"{_maintenance_worth(fitted, held_out)}"
    )


def _maintenance_worth(fitted: float, held_out: float) -> str:
    """What choosing the months saves against the same plan with every overhaul on its usual date."""
    if not is_tie(fitted) and not is_tie(held_out) and fitted > 0 and held_out > 0:
        return (
            f"Against the same plan with usual dates, choosing the months saves ${fitted:,.1f}M in sample "
            f"and ${held_out:,.1f}M on held-out weather years. {GROSS_SAVING_NOTE}"
        )
    return (
        f"Against the same plan with usual dates, choosing the months changes expected cost by "
        f"{change_or_none(-fitted)} in sample and {change_or_none(-held_out)} on held-out weather years."
    )


def health_table(metrics: pd.DataFrame) -> str:
    rows = [
        [label_of(row.model), f"{row.rmse:.2f}", f"{row.nasa_score:.1f}"]
        for row in metrics.sort_values("rmse").itertuples()
    ]
    return markdown_table(["Model", "RMSE (cycles)", "NASA score"], rows)


def health_sentence(tables: Tables) -> str:
    health = tables["art_asset_health"]
    derates = tables["art_capacity_derates"]
    movable = set(tables["art_maintenance_schedule"]["asset_id"])
    overdue = set(derates.loc[derates["reason"] == "overhaul", "asset_id"]) - movable
    due = len(movable) + len(overdue)
    sentence = (
        f"{int(health['is_alert'].astype(bool).sum())} of {len(health)} compressor units raise an anomaly alert "
        f"at a {FALSE_ALARM_RATE:.0%} false-alarm rate. {due} are due for overhaul inside the plan year."
    )
    if overdue:
        sentence += f" {len(overdue)} of those are already due, so the plan has no choice of month for them."
    return sentence


def inspection_table(metrics: pd.DataFrame) -> str:
    rows = [
        [label_of(row.embedder), f"{row.recall_at_1:.3f}", f"{row.mean_ap:.3f}"] for row in metrics.itertuples()
    ]
    return markdown_table(["Embedder", "Recall@1", "Mean average precision"], rows)


def _scored_findings(tables: Tables) -> tuple[pd.DataFrame, int]:
    """The default embedder's findings beside the truth, and how many of them match it."""
    scored = tables["art_inspection_findings"].merge(tables["eval_inspection_truth"], on="image_id")
    return scored, int((scored["predicted_class"] == scored["true_class"]).sum())


def findings_sentence(tables: Tables) -> str:
    scored, correct = _scored_findings(tables)
    defects = scored.loc[scored["predicted_class"] != "clean", "predicted_class"].value_counts()
    found = joined([
        f"{count} {name.replace('_', ' ')} photo{'s' if count > 1 else ''}" for name, count in defects.items()
    ])
    return (
        f"The default embedder's classification matches the seeded truth on {correct} of {len(scored)} asset "
        f"photos. It finds {found or 'no defects'}."
    )


def _views_of(tables: Tables, kind: str) -> pd.DataFrame:
    """The rows of one kind of model, indexed by model."""
    values = tables["eval_model_value"]
    return values[values["kind"] == kind].set_index("model")


def _added_musd(amount: float) -> str:
    return f"{round(amount, 2) + 0.0:+,.2f}"  # adding 0.0 turns -0.0 into 0.0


def _added_money(amount: float) -> str:
    signed = _added_musd(amount)
    return f"{signed[0]}${signed[1:]}M"


def _value_table(views: pd.DataFrame, metric_name: str, metrics: Mapping[str, str]) -> str:
    """``metrics`` holds each model's existing score as printed, in the order of the rows. The truth comes last."""
    rows = [
        [
            label_of(model), metrics.get(model, ""),
            f"{views.loc[model, 'expected_cost_musd']:,.2f}",
            _added_musd(views.loc[model, "added_cost_musd"]),
            served(views.loc[model, "lowest_served_fraction"]),
        ]
        for model in (*metrics, TRUTH)
    ]
    header = [
        "Model", metric_name, "Expected cost on true capacity ($M), fitted years", "Added cost against the truth ($M)",
        "Lowest single case served on true capacity",
    ]
    return markdown_table(header, rows)


def _added_costs(views: pd.DataFrame, models: Sequence[str]) -> str:
    return joined([f"{_added_money(views.loc[model, 'added_cost_musd'])} for {label_of(model)}" for model in models])


def turbine_value_section(tables: Tables) -> str:
    views = _views_of(tables, TURBINE)
    metrics = tables["art_asset_health_metrics"].sort_values("rmse")
    rmse = {row.model: f"{row.rmse:.2f}" for row in metrics.itertuples()}
    return "\n\n".join([
        "What each model's errors cost the supply plan. Each row plans on that model's remaining lives and costs the "
        "commitments on the true ones, with the inspection findings at the truth in both.",
        _value_table(views, "RMSE (cycles)", rmse),
        "On true capacity the committed nominations and peaking contracts stay, and gas nominated above what the "
        "pipeline can carry is paid for and not received. A chosen overhaul month stays, starting on its first day "
        "or on the usual date if the plan kept that, and a unit that reaches its true end of life first is out "
        f"from then until the overhaul ends. A unit with no overhaul committed is out for {OVERHAUL_DAYS} days "
        "from its true end of life. A missed failure has no penalty of its own: it costs what losing those days "
        "costs, including gas already nominated that the pipeline can no longer carry.",
    ])


def inspection_value_section(tables: Tables) -> str:
    views = _views_of(tables, INSPECTION)
    metrics = tables["art_inspection_metrics"]
    recall = {row.embedder: f"{row.recall_at_1:.3f}" for row in metrics.itertuples()}
    scored, correct = _scored_findings(tables)
    default, *others = recall
    if correct == len(scored) and _added_musd(views.loc[default, "added_cost_musd"]) == _added_musd(0.0):
        result = (
            f"The default embedder matches the truth on all {len(scored)} asset photos, so its added cost is zero. "
            f"The added cost is {_added_costs(views, others)}."
        )
    else:
        result = f"On the fitted years, the added cost against the truth is {_added_costs(views, list(recall))}."
    first = tables["art_supply_plan"].iloc[0]
    return "\n\n".join([
        "What each embedder's errors cost the supply plan. Each row plans on that embedder's findings and costs the "
        "commitments on the true defects, with the turbines' remaining lives at the truth in both.",
        _value_table(views, "Recall@1", recall),
        f"{result} Every repair starts with the plan year and lasts at most {max(REPAIR_DAYS.values())} days, so "
        f"these costs show only what a wrong finding does in {month_name(first['month'])}, when the run's plan "
        f"nominates {first['nomination_mmcf']:,.0f} of the {first['pipeline_cap_mmcf']:,.0f} MMcf the pipeline can "
        "carry.",
    ])
