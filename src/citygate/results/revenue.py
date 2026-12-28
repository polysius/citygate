"""Write "Revenue variance"."""

from __future__ import annotations

import pandas as pd

from citygate.report.fmt import joined
from citygate.results.fmt import month_name, signed_musd


def variance_sentence(variance: pd.DataFrame) -> str:
    months = variance["month"]
    total = variance["total_variance_musd"].sum()
    effects = joined([
        f"a {name} effect of {signed_musd(variance[f'{name}_effect_musd'].sum())}"
        for name in ("weather", "volume", "mix", "price")
    ])
    return (
        f"Revenue from {month_name(months.min())} to {month_name(months.max())} came in ${abs(total):,.1f}M "
        f"{'above' if total >= 0 else 'below'} a normal-weather forecast. The variance splits into {effects}."
    )
