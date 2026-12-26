import pandas as pd

from citygate.world.sendout import disaggregate


def test_every_derived_month_sums_back_to_the_published_total(real_gold_frames):
    # assign, not item assignment: the frames are shared by the whole session, and an added column would show up
    # in every warehouse later tests build from them.
    sendout = real_gold_frames["fct_sendout_daily"].assign(
        month=lambda f: pd.to_datetime(f["date"]).dt.to_period("M").dt.to_timestamp()
    )
    gas = real_gold_frames["fct_gas_monthly"].assign(month=lambda f: pd.to_datetime(f["month"])).set_index("month")
    sums = sendout.groupby(["month", "sector"])["mmcf"].sum().unstack()
    for sector in ("residential", "commercial"):
        published = gas.loc[sums.index, f"{sector}_mmcf"]
        assert (sums[sector] - published).abs().max() < 1e-6


def test_cold_days_get_more_gas_than_mild_days_in_the_same_month():
    # A cold-then-mild January and a warm July, so the fit sees demand rise with HDD.
    weather = pd.DataFrame({
        "date": list(pd.date_range("2021-01-01", "2021-01-31")) + list(pd.date_range("2021-07-01", "2021-07-31")),
        "tmax_f": [20.0] * 10 + [50.0] * 21 + [85.0] * 31,
        "tmin_f": [10.0] * 10 + [40.0] * 21 + [70.0] * 31,
    })
    gas = pd.DataFrame({
        "month": pd.to_datetime(["2021-01-01", "2021-07-01"]),
        "residential_mmcf": [31_000.0, 8_000.0],
        "commercial_mmcf": [9_000.0, 5_000.0],
    })
    january = disaggregate(gas, weather).query("sector == 'residential'").head(31)["mmcf"].to_numpy()
    assert january[0] > january[-1]


def test_derived_days_stop_at_the_last_published_month(real_gold_frames):
    last_day = pd.to_datetime(real_gold_frames["fct_sendout_daily"]["date"]).max()
    last_month = pd.to_datetime(real_gold_frames["fct_gas_monthly"]["month"]).max()
    assert last_day == last_month + pd.offsets.MonthEnd(0)
