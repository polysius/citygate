import numpy as np
import pytest

from citygate.vision.index import GalleryIndex, l2_normalize


def brute_force_neighbours(gallery: np.ndarray, query: np.ndarray, k: int) -> list[int]:
    """The definition of exact search: score every gallery vector, sort, take k."""
    unit_query = query / np.linalg.norm(query)
    scores = [float(vector / np.linalg.norm(vector) @ unit_query) for vector in gallery]
    return sorted(range(len(gallery)), key=lambda i: -scores[i])[:k]


@pytest.mark.parametrize("k", [1, 5, 40])
def test_numpy_search_returns_the_brute_force_neighbours(k):
    rng = np.random.default_rng(0)
    gallery, queries = rng.normal(size=(120, 48)), rng.normal(size=(15, 48))

    scores, ids = GalleryIndex(gallery).search(queries, k)

    for query, found in zip(queries, ids, strict=True):
        assert found.tolist() == brute_force_neighbours(gallery, query, k)
    assert (np.diff(scores, axis=1) <= 1e-12).all()  # best first


def test_scores_are_cosine_similarities():
    gallery = np.array([[3.0, 0.0], [0.0, 2.0], [1.0, 1.0]])

    scores, ids = GalleryIndex(gallery).search(np.array([[5.0, 0.0]]), 3)

    assert ids[0].tolist() == [0, 2, 1]
    assert scores[0] == pytest.approx([1.0, np.sqrt(0.5), 0.0])


def test_k_larger_than_the_gallery_returns_every_item():
    _, ids = GalleryIndex(np.eye(3)).search(np.eye(3)[:1], 10)

    assert ids.shape == (1, 3)
    assert ids[0, 0] == 0


def test_a_zero_vector_does_not_produce_nan():
    assert np.isfinite(l2_normalize(np.zeros((2, 4)))).all()
