import numpy as np

from citygate.recsys.domain import in_holdout
from citygate.recsys.pipeline import MODEL_ORDER, TWO_STAGE, run_recsys
from citygate.recsys.synth import make_world
from tests.timing import stopwatch


def test_two_stage_ranker_beats_popularity_on_the_test_window(full_result):
    metrics = full_result.metrics.set_index("model")
    print("\nNDCG@10 / recall@10 / MRR / coverage on the test window")
    print(full_result.metrics.round(4).to_string(index=False))
    assert tuple(metrics.index) == MODEL_ORDER
    ranker, popularity = metrics.loc[TWO_STAGE], metrics.loc["popularity"]
    assert ranker["ndcg_at_10"] > 1.05 * popularity["ndcg_at_10"]
    assert ranker["recall_at_10"] > popularity["recall_at_10"]
    assert ranker["ndcg_at_10"] >= metrics["ndcg_at_10"].drop(TWO_STAGE).max()


def test_personalised_models_cover_more_of_the_catalogue_than_popularity(full_result):
    coverage = full_result.metrics.set_index("model")["coverage"]
    assert coverage["als"] > coverage["popularity"]
    assert coverage[TWO_STAGE] > coverage["popularity"]


def test_recommendations_are_top_ten_per_customer_with_probabilities(world, full_result):
    customers, offers, _ = world
    recs = full_result.recommendations
    sizes = recs.groupby("customer_id").size()
    # A commercial customer who has already acted on most of the few rooftop offers has fewer left, or none.
    assert sizes.max() == 10 and len(sizes) >= 0.995 * len(customers)
    assert (sizes == 10).mean() > 0.99
    assert not recs.duplicated(["customer_id", "offer_id"]).any()
    assert (recs.groupby("customer_id")["rank"].apply(lambda r: r.tolist() == list(range(1, len(r) + 1)))).all()
    assert recs["enroll_probability"].between(0, 1).all() and recs["enroll_probability"].gt(0).all()
    ordered = recs.sort_values(["customer_id", "rank"])
    assert (ordered.groupby("customer_id")["score"].diff().dropna() <= 1e-12).all()
    joined = recs.merge(customers[["customer_id", "segment"]]).merge(offers[["offer_id", "category"]])
    assert ((joined["segment"] == "commercial") == (joined["category"] == "commercial_rtu")).all()


def test_recommendations_skip_offers_the_customer_already_acted_on(world, full_result):
    _, _, events = world
    acted = events[events["event"] != "view"][["customer_id", "offer_id"]].drop_duplicates()
    overlap = full_result.recommendations.merge(acted, on=["customer_id", "offer_id"])
    assert overlap.empty


def test_enrolment_probability_is_the_extra_chance_that_showing_the_offer_causes(world, full_result):
    customers, _, _ = world
    recs = full_result.recommendations
    residential = customers.loc[customers["segment"] == "residential", "customer_id"]
    mailed = recs[(recs["rank"] <= 3) & recs["customer_id"].isin(residential)]
    per_customer = mailed.groupby("customer_id")["enroll_probability"].sum().mean()
    # Three offers shown once cause less than the roughly ten a year that the log's customers saw.
    participation = full_result.lift.participation
    assert 0.002 < per_customer < participation.difference
    # A pair whose clicks convert better than average may carry a scale above 1, but never a chance above 1.
    assert recs["enroll_probability"].between(0, 1).all()
    best = recs.query("rank == 1")["enroll_probability"].mean()
    tenth = recs.query("rank == 10")["enroll_probability"].mean()
    assert best > tenth


def test_customers_who_were_never_shown_an_offer_still_get_recommendations(world, full_result):
    customers, _, _ = world
    holdout = customers.loc[in_holdout(customers["customer_id"]), "customer_id"]
    assert holdout.isin(full_result.recommendations["customer_id"]).mean() > 0.99


def test_candidates_hold_most_of_the_new_engagements(full_result):
    assert full_result.candidate_recall > 0.5


def test_recommend_runs_inside_the_time_budget(world):
    customers, offers, events = world
    with stopwatch() as timing:
        run_recsys(customers, offers, events, seed=7)
    # The run took 14 s of CPU when this budget was set; about 3 times that.
    assert timing.cpu_seconds < 42


def test_changing_the_log_changes_the_recommendations():
    """Remove every event of the most-recommended offer: it must disappear from the output."""
    customers, offers, events = make_world(11, 800, 80)
    base = run_recsys(customers, offers, events, seed=11)
    top_offer = base.recommendations["offer_id"].value_counts().index[0]
    changed = run_recsys(customers, offers, events[events["offer_id"] != top_offer], seed=11)
    assert (base.recommendations["offer_id"] == top_offer).sum() > 0
    assert top_offer not in set(changed.recommendations["offer_id"])
    assert not np.array_equal(base.recommendations["offer_id"], changed.recommendations["offer_id"])
