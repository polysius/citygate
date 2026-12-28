import numpy as np
import pandas as pd

from citygate.recsys.als import AlsConfig, apply_matrix, fit_als, regularised_gram
from citygate.recsys.baselines import ItemItemCf, Popularity
from citygate.recsys.candidates import generate_candidates
from citygate.recsys.domain import heating_fit
from citygate.recsys.features import pair_features
from citygate.recsys.registry import RetrieverConfig, fit_retrievers
from citygate.recsys.retrieval import EmbeddingRetriever, tie_break_key, top_k_unseen
from citygate.recsys.table import MS_PER_DAY, binary_user_item


def log(pairs, times=None) -> pd.DataFrame:
    return pd.DataFrame({"user": [p[0] for p in pairs], "item": [p[1] for p in pairs], "rating": 5.0,
                         "timestamp": times if times is not None else [0] * len(pairs)})


def no_blocks(scores):
    return np.zeros(scores.shape, dtype=bool)


def test_top_k_skips_blocked_items_and_breaks_ties_with_the_shuffled_id():
    scores = np.array([[5.0, 9.0, 9.0, 1.0, 7.0]])
    blocked = np.array([[False, True, False, False, False]])
    assert top_k_unseen(scores, blocked, 3).tolist() == [[2, 4, 0]]
    tied = top_k_unseen(scores, no_blocks(scores), 2)[0]
    assert set(tied) == {1, 2}
    assert tie_break_key(tied[0]) < tie_break_key(tied[1])


def test_top_k_pads_when_too_few_items_are_unblocked():
    scores = np.array([[1.0, 2.0]])
    assert top_k_unseen(scores, np.array([[True, False]]), 3).tolist() == [[1, -1, -1]]


def test_embedding_retriever_recommends_highest_inner_products_and_skips_blocked():
    retriever = EmbeddingRetriever(np.array([[1.0, 0.0]]), np.array([[0.5, 9.0], [2.0, 9.0], [1.0, 9.0]]))
    scores = retriever.score_matrix()
    assert top_k_unseen(scores, no_blocks(scores), 2).tolist() == [[1, 2]]
    assert top_k_unseen(scores, np.array([[False, True, False]]), 2).tolist() == [[2, 0]]


def test_popularity_ranks_by_count_and_skips_seen_items():
    train = log([(0, 2), (1, 2), (2, 2), (0, 1), (1, 1), (2, 0)])
    scores = Popularity(4, 4, train).score_matrix()
    assert top_k_unseen(scores, no_blocks(scores), 2)[0].tolist() == [2, 1]
    blocked = np.zeros(scores.shape, dtype=bool)
    blocked[0, 2] = True
    assert top_k_unseen(scores, blocked, 2)[0].tolist() == [1, 0]


def test_recent_popularity_ignores_old_interactions():
    day = int(MS_PER_DAY)
    train = log([(0, 0), (1, 0), (2, 0), (0, 1)], [0, 0, 0, 100 * day])
    scores = Popularity(3, 2, train, window_days=90).score_matrix()
    assert top_k_unseen(scores, no_blocks(scores), 1)[0].tolist() == [1]


def test_item_cf_recommends_items_that_co_occur_with_the_history():
    # Users 0 and 1 both hold items 0 and 1; user 2 holds only item 0.
    train = log([(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (3, 2)])
    scores = ItemItemCf(4, 3, 5, train).score_matrix()
    seen = binary_user_item(train, 4, 3).toarray().astype(bool)
    assert top_k_unseen(scores[[2]], seen[[2]], 1).tolist() == [[1]]


def test_als_gram_matrix_adds_the_regularisation_to_the_diagonal():
    gram = regularised_gram(np.array([[1.0, 2.0], [3.0, 4.0]]), 0.5)
    assert np.allclose(gram, [[10.5, 14.0], [14.0, 20.5]])


def test_als_matrix_product_matches_the_explicit_sum():
    # gram = I, one observed vector y = (1, 2), weight 2, input (1, 1): x + 2 (y.x) y = (7, 13)
    observed = binary_user_item(log([(0, 0)]), 1, 1)
    out = apply_matrix(np.eye(2), 2.0, observed, np.array([[1.0, 2.0]]), np.array([[1.0, 1.0]]))
    assert np.allclose(out, [[7.0, 13.0]])


def test_als_separates_two_taste_groups():
    # Users 0-9 like items 0-4 and users 10-19 like items 5-9.
    pairs = [(u, (u // 10) * 5 + (u + offset) % 5) for u in range(20) for offset in range(4)]
    train = log(pairs)
    model = fit_als(20, 10, train, AlsConfig(factors=4, regularization=0.01, iterations=10, alpha=40.0), seed=0)
    scores = model.score_matrix()
    seen = binary_user_item(train, 20, 10).toarray().astype(bool)
    assert top_k_unseen(scores[[0]], seen[[0]], 1)[0, 0] < 5
    assert top_k_unseen(scores[[15]], seen[[15]], 1)[0, 0] >= 5


def test_a_customer_with_no_history_is_only_offered_what_others_engaged_with():
    """Offers 2 to 5 have no events and customer 2 has none, so no retriever can say anything about them."""
    history = log([(0, 0), (0, 1), (1, 0)], times=[0, 1, 2])
    retrievers = fit_retrievers(3, 6, history, RetrieverConfig(), seed=1)
    frame = generate_candidates(retrievers, np.array([2]), np.zeros((3, 6), dtype=bool), per_retriever=4, seed=1)
    assert sorted(frame.items) == [0, 1]


def test_pair_heating_fit_matches_each_pairs_own_category_and_heating_system():
    customers = pd.DataFrame({
        "heating_system": ["gas_furnace", "gas_boiler", "a_system_no_offer_lists"],
        "income_tier": ["low", "middle", "high"],
        "annual_therms": [500.0, 700.0, 900.0],
    })
    offers = pd.DataFrame({
        "category": ["high_efficiency_furnace", "boiler_tuneup"],
        "annual_therm_savings": [130.0, 45.0],
        "upfront_cost_usd": [7_000.0, 250.0],
        "rebate_usd": [1_500.0, 250.0],
    })
    users = np.array([2, 0, 1, 1, 0])
    items = np.array([0, 0, 1, 0, 1])
    expected = [
        heating_fit(offers["category"][item], customers["heating_system"][user])
        for user, item in zip(users, items, strict=True)
    ]
    assert pair_features(users, items, customers, offers)["pair_heating_fit"].tolist() == expected


def test_pair_features_of_no_pairs_is_an_empty_frame():
    customers = pd.DataFrame({"heating_system": ["gas_furnace"], "income_tier": ["low"], "annual_therms": [500.0]})
    offers = pd.DataFrame({
        "category": ["boiler_tuneup"], "annual_therm_savings": [45.0], "upfront_cost_usd": [250.0], "rebate_usd": [0.0],
    })
    no_pairs = np.array([], dtype=int)
    assert pair_features(no_pairs, no_pairs, customers, offers).empty
