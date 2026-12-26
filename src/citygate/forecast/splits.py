"""Rolling-origin folds with a purge gap. Chronological only.

Each fold lays out five spans in time order, positions counted in days from the series start::

    [ fit ............ ][ calibration ][ purge gap ][ test ]
    0              fit_end        train_end             test_end

The model trains on ``fit`` only. Conformal half-widths come from residuals on ``calibration``,
which the model never saw. The caller makes the purge gap at least as long as the longest horizon, so
no day the model trained or calibrated on sits within a horizon of a test day. Test windows tile the
end of the series.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    fold_id: int
    fit_end: int  # last day (inclusive) the model trains on
    train_end: int  # last calibration day (inclusive)
    test_start: int
    test_end: int  # exclusive
    purge_size: int

    @property
    def calibration_start(self) -> int:
        return self.fit_end + 1


def generate_folds(
    n_samples: int, n_folds: int, test_size: int, purge_size: int, calibration_size: int, min_fit_size: int = 365 * 3,
) -> list[Fold]:
    """``n_folds`` consecutive test windows of ``test_size`` days ending at the last day."""
    folds = []
    first_test_start = n_samples - n_folds * test_size
    for i in range(n_folds):
        test_start = first_test_start + i * test_size
        train_end = test_start - purge_size - 1
        fit_end = train_end - calibration_size
        if fit_end + 1 < min_fit_size:
            raise ValueError(
                f"fold {i} would fit on {fit_end + 1} days; need {min_fit_size} (series has {n_samples})"
            )
        folds.append(Fold(i, fit_end, train_end, test_start, test_start + test_size, purge_size))
    return folds
