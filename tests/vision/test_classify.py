import numpy as np
import pytest
from PIL import Image

from citygate.vision.classify import classify, leave_one_out, vote
from citygate.vision.embedders import ClipEmbedder, ColourHistogramEmbedder, HandcraftedEmbedder, RawPixelEmbedder
from citygate.vision.nodes import inspect_photos


def test_vote_confidence_is_the_winners_similarity_weighted_share():
    result = vote(np.array([0.9, 0.8, 0.5]), ["crack", "crack", "clean"])

    assert result.label == "crack"
    assert result.confidence == pytest.approx(1.7 / 2.2)


def test_a_close_minority_can_outvote_a_distant_majority():
    result = vote(np.array([0.99, 0.2, 0.2, 0.2]), ["pitting", "clean", "clean", "clean"])

    assert result.label == "pitting"


def test_a_tie_goes_to_the_class_listed_first_so_results_repeat():
    assert vote(np.array([0.5, 0.5]), ["hotspot", "crack"]).label == "crack"


def test_classify_votes_over_the_k_nearest_library_vectors():
    library = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])

    votes = classify(np.array([[1.0, 0.05], [0.05, 1.0]]), library, ["crack", "crack", "clean", "clean"], k=2)

    assert [v.label for v in votes] == ["crack", "clean"]


def test_leave_one_out_does_not_let_a_photo_find_itself():
    # Two classes of identical vectors: recall is 1.0 only because the *other* members match.
    embeddings = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    assert leave_one_out(embeddings, ["a", "a", "b", "b"]) == (1.0, 1.0)
    # A lone photo of a class has nothing else to find, so it is not counted against the embedder.
    assert leave_one_out(np.array([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0]]), ["a", "a", "b"]) == (1.0, 1.0)


def library_embeddings(world, embedder):
    photos = [Image.open(world.settings.resolve(p)).convert("RGB") for p in world.library["path"]]
    return embedder.encode_images(photos)


def test_handcrafted_beats_raw_pixels_and_clears_the_recall_bar(world, record_property):
    labels = world.library["label"].tolist()
    handcrafted, _ = leave_one_out(library_embeddings(world, HandcraftedEmbedder()), labels)
    raw, _ = leave_one_out(library_embeddings(world, RawPixelEmbedder()), labels)
    record_property("recall_at_1", {"handcrafted": handcrafted, "raw_pixel": raw})
    print(f"leave-one-out recall@1: handcrafted {handcrafted:.3f}, raw pixels {raw:.3f}")

    assert handcrafted >= 0.85
    assert handcrafted > raw + 0.3


def test_inspection_photos_are_classified_close_to_their_truth(world):
    findings = inspect_photos(world.inspections, world.library, world.settings)

    scored = findings.frame.merge(world.truth, on="image_id")
    assert (scored["predicted_class"] == scored["true_class"]).mean() >= 0.85


def test_embeddings_are_unit_vectors_of_a_fixed_size(world):
    photos = [Image.open(world.settings.resolve(p)) for p in world.library["path"][:4]]

    vectors = HandcraftedEmbedder().encode_images(photos)

    assert vectors.shape[0] == 4
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0)


def test_the_colour_histogram_ignores_where_colours_are():
    # It knows nothing about shapes or defects: moving the pixels around changes nothing.
    pixels = np.random.default_rng(0).integers(0, 256, size=(40, 60, 3), dtype=np.uint8)
    shuffled = np.random.default_rng(1).permutation(pixels.reshape(-1, 3)).reshape(pixels.shape)

    vectors = ColourHistogramEmbedder().encode_images([Image.fromarray(pixels), Image.fromarray(shuffled)])

    assert vectors[0] == pytest.approx(vectors[1])
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0)


def test_clip_embedder_gives_unit_vectors():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    try:
        embedder = ClipEmbedder()
    except OSError:  # the weights are not cached and tests never use the network
        pytest.skip("CLIP weights are not available offline")

    vectors = embedder.encode_images([Image.new("RGB", (96, 96), "gray")])

    assert vectors.shape == (1, 512)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0)
