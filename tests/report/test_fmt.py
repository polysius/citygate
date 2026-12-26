import pytest

from citygate.report.fmt import served_percent


@pytest.mark.parametrize(
    ("fraction", "shown"),
    [
        (0.991, "99.1%"),  # above the target: one decimal
        (0.98, "98.0%"),  # on the target
        (0.9796, "97.96%"),  # one decimal would print 98.0% for a miss
        (0.97996, "97.996%"),
        (0.9712, "97.1%"),  # a clear miss needs no extra decimal
    ],
)
def test_a_miss_of_the_target_never_prints_as_the_target(fraction, shown):
    assert served_percent(fraction, 0.98) == shown
