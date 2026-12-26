import pytest

from citygate.report.fmt import joined, served_percent
from citygate.report.sections_plan import limits_in_words


@pytest.mark.parametrize(
    ("fraction", "shown"),
    [
        (0.991, "99.1%"),  # above the target: one decimal
        (0.98, "98.0%"),  # on the target
        (0.9796, "97.96%"),  # one decimal would print 98.0% for a miss
        (0.97996, "97.996%"),
        (0.9712, "97.1%"),  # a clear miss needs no extra decimal
        (0.9995, "99.95%"),  # one decimal would print a shortfall as full service
        (1.0, "100.0%"),
    ],
)
def test_a_miss_never_prints_as_the_target_or_as_full_service(fraction, shown):
    assert served_percent(fraction, 0.98) == shown


@pytest.mark.parametrize(
    ("words", "listed"),
    [([], ""), (["pipeline"], "pipeline"), (["pipeline", "peaking"], "pipeline and peaking"),
     (["pipeline", "storage withdrawal", "peaking"], "pipeline, storage withdrawal and peaking")],
)
def test_words_are_listed_as_a_sentence_lists_them(words, listed):
    assert joined(words) == listed


def test_stored_limits_read_as_a_sentence():
    assert limits_in_words("pipeline, storage withdrawal, peaking") == "pipeline, storage withdrawal and peaking"
