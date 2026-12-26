import pandas as pd

from citygate.core.memo import cache_by_content


def _counted_doubling():
    calls = []

    def double(frame: pd.DataFrame) -> pd.DataFrame:
        calls.append(1)
        return frame * 2

    return cache_by_content(double), calls


def test_equal_contents_are_computed_once_and_changed_contents_again():
    double, calls = _counted_doubling()
    assert double(pd.DataFrame({"a": [1.0, 2.0]}))["a"].tolist() == [2.0, 4.0]
    assert double(pd.DataFrame({"a": [1.0, 2.0]}))["a"].tolist() == [2.0, 4.0]
    assert len(calls) == 1
    assert double(pd.DataFrame({"a": [1.0, 3.0]}))["a"].tolist() == [2.0, 6.0]
    assert len(calls) == 2


def test_changing_a_result_does_not_change_the_next_one():
    double, _ = _counted_doubling()
    frame = pd.DataFrame({"a": [1.0]})
    first = double(frame)
    first.loc[0, "a"] = -1.0
    assert double(frame)["a"].tolist() == [2.0]
