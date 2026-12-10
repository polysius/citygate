from datetime import date

from citygate.core.plan import as_of, plan_start, plan_year


def test_the_plan_year_starts_after_the_last_published_month(real_gold):
    # The committed EIA extract ends in August 2026.
    assert plan_start(real_gold) == date(2026, 9, 1)
    assert as_of(real_gold) == date(2026, 8, 31)
    assert plan_year(real_gold)[-1] == date(2027, 8, 1)
