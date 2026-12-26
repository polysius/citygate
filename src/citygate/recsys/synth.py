"""A seeded customer, offer and interaction world with real structure for a recommender to learn.

Customers carry a latent preference vector derived from their attributes plus noise; each offer
carries one derived from its category plus noise. Their dot product is the affinity. Affinity
steers who is shown an offer a little, who clicks a lot, and who enrols from a click. Offers also
differ in popularity (a skew independent of affinity), and exposure follows the heating season.
That gives popularity a strong baseline, and leaves room for personalisation to beat it.

Enrolment has two sources. A few customers enrol on their own, without ever being shown anything.
Showing an offer adds to that, through a click. The customers in the holdout are shown nothing, so
the difference between them and everyone else is what the offers cause. Both rates are assumed, and
chosen so that a few percent of customers take part in a year, as utility efficiency programs do.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from citygate.core.catalog import SOURCES_BY_NAME
from citygate.core.settings import Settings
from citygate.recsys.domain import (
    CATEGORIES,
    COMMERCIAL,
    COMMERCIAL_HEATING,
    HEATING_SYSTEMS,
    INCOME_BUDGET_USD,
    INCOME_TIERS,
    PRICE_PER_THERM_USD,
    RESIDENTIAL,
    RESIDENTIAL_HEATING,
    THERMS_PER_SQFT,
    heating_fit,
    in_holdout,
    offer_segment,
)

LOG_START = date(2024, 9, 1)
LOG_END = date(2026, 8, 31)  # the last day of events; the plan year starts the day after
OFFERS_START = date(2023, 3, 1)
LAST_LAUNCH = date(2026, 6, 15)
DEFAULT_CUSTOMERS = 4_000
DEFAULT_OFFERS = 250
RESIDENTIAL_SHARE = 0.9
LATENT_DIM = 8
CUSTOMER_NOISE, OFFER_NOISE = 0.35, 0.3  # standard deviation of the part of taste that attributes do not explain

# Streams, so changing the customer count does not reshuffle the offers.
CUSTOMER_STREAM, OFFER_STREAM, EVENT_STREAM, OWN_ENROLMENT_STREAM = 1, 2, 3, 4

# Towns with their share of customers, how old their housing is (years added) and income mix
# (probabilities of low, moderate, middle, high).
TOWNS = {
    "Boston": (0.16, 25, (0.25, 0.30, 0.28, 0.17)),
    "Cambridge": (0.06, 20, (0.12, 0.20, 0.33, 0.35)),
    "Somerville": (0.05, 30, (0.18, 0.30, 0.32, 0.20)),
    "Worcester": (0.10, 25, (0.30, 0.34, 0.26, 0.10)),
    "Springfield": (0.08, 22, (0.40, 0.33, 0.20, 0.07)),
    "Lowell": (0.07, 18, (0.30, 0.34, 0.25, 0.11)),
    "Brockton": (0.06, 8, (0.32, 0.36, 0.24, 0.08)),
    "Quincy": (0.06, 10, (0.20, 0.30, 0.32, 0.18)),
    "Newton": (0.06, 5, (0.05, 0.12, 0.33, 0.50)),
    "Lynn": (0.06, 20, (0.34, 0.36, 0.22, 0.08)),
    "Framingham": (0.07, -8, (0.15, 0.28, 0.37, 0.20)),
    "Waltham": (0.06, 0, (0.14, 0.26, 0.38, 0.22)),
    "Salem": (0.07, 28, (0.22, 0.32, 0.30, 0.16)),
}
VARIANTS = ("Standard", "Income-Eligible", "Spring Promotion", "Fall Promotion", "Contractor Direct",
            "Bundle", "Multi-Family", "Instant Discount", "Winter Campaign", "Neighborhood Pilot")

# How strongly each part of the world moves the funnel (log-odds per standard deviation of affinity).
EXPOSURE_TARGETING = 0.9
POPULARITY_SKEW = 0.7
CLICK_BASE, CLICK_SLOPE = -2.2, 1.6
ENROLL_BASE, ENROLL_SLOPE = -6.0, 1.0
VIEWS_PER_CUSTOMER_YEAR = 9.0
OWN_ENROLMENTS_PER_CUSTOMER_YEAR = 0.015  # nobody showed them an offer


def _rng(settings: Settings, stream: int) -> np.random.Generator:
    return np.random.default_rng([settings.seed, stream])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / x.std()


# --- Customers ---------------------------------------------------------------------------------


def make_customers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    town_names = list(TOWNS)
    town_share = np.array([TOWNS[t][0] for t in town_names])
    town_idx = rng.choice(len(town_names), size=n, p=town_share / town_share.sum())
    town_age_shift = np.array([TOWNS[t][1] for t in town_names])[town_idx]
    income_probs = np.array([TOWNS[t][2] for t in town_names])[town_idx]
    income_idx = (rng.random(n)[:, None] > income_probs.cumsum(axis=1)).sum(axis=1).clip(0, len(INCOME_TIERS) - 1)

    commercial = rng.random(n) > RESIDENTIAL_SHARE
    home_age = np.clip(rng.gamma(4.0, 12.0, n) + town_age_shift * 0.6, 1, 180).round()
    # Older homes are a little smaller, richer households live in bigger ones.
    area_median = 1_850 * (1 + 0.09 * (income_idx - 1.5)) * (1 - 0.0016 * (home_age - 50))
    floor_area = rng.lognormal(np.log(area_median), 0.33)
    floor_area = np.where(commercial, rng.lognormal(np.log(14_000), 0.7, n), floor_area).round(-1)

    heating = np.empty(n, dtype=object)
    res_probs = np.array([0.34, 0.36, 0.08, 0.10, 0.12])
    # Wealthier households are likelier to already pair gas with a heat pump.
    res_choice = np.array([
        rng.choice(len(RESIDENTIAL_HEATING), p=_residential_heating_probs(res_probs, tier)) for tier in income_idx
    ])
    com_choice = rng.choice(len(COMMERCIAL_HEATING), size=n, p=[0.5, 0.3, 0.2])
    for i in range(n):
        heating[i] = COMMERCIAL_HEATING[com_choice[i]] if commercial[i] else RESIDENTIAL_HEATING[res_choice[i]]

    age_factor = np.clip(1 + 0.004 * (home_age - 50), 0.8, 1.3)
    intensity = np.array([THERMS_PER_SQFT[h] for h in heating])
    therms = floor_area * intensity * np.where(commercial, 1.0, age_factor) * rng.lognormal(0, 0.15, n)

    signup_days = rng.beta(2.2, 1.0, n) * 365 * 30  # most customers are long-standing
    signup = date(2026, 8, 20) - np.array([timedelta(days=int(d)) for d in signup_days])
    return pd.DataFrame({
        "customer_id": [f"C{i + 1:05d}" for i in range(n)],
        "segment": np.where(commercial, COMMERCIAL, RESIDENTIAL),
        "town": [town_names[i] for i in town_idx],
        "home_age_years": home_age.astype(int),
        "floor_area_sqft": floor_area.astype(int),
        "heating_system": heating,
        "income_tier": [INCOME_TIERS[i] for i in income_idx],
        "annual_therms": therms.round().astype(int),
        "signup_date": [d.isoformat() for d in signup],
    })


def _residential_heating_probs(base: np.ndarray, income_tier: int) -> np.ndarray:
    probs = base.copy()
    probs[2] *= 0.5 + income_tier * 0.8  # gas_plus_heat_pump
    probs[4] *= 1.6 - income_tier * 0.4  # gas_space_heater
    return probs / probs.sum()


# --- Offers ------------------------------------------------------------------------------------


def make_offers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    shares = np.array([c.share_of_catalogue for c in CATEGORIES])
    counts = np.maximum(1, np.floor(shares / shares.sum() * n).astype(int))
    counts[np.argsort(-shares)[: n - counts.sum()]] += 1  # hand the remainder to the biggest categories
    rows = []
    for spec, count in zip(CATEGORIES, counts, strict=True):
        for k in range(count):
            savings = max(10.0, rng.normal(*spec.savings_therms))
            cost = spec.cost_usd * rng.lognormal(0, 0.18)
            rebate = cost * rng.uniform(*spec.rebate_share)
            launched = OFFERS_START + timedelta(days=int(rng.integers(0, (LAST_LAUNCH - OFFERS_START).days)))
            rows.append({
                "category": spec.name,
                "title": f"{spec.label}, {VARIANTS[k % len(VARIANTS)]} {launched.year}",
                "annual_therm_savings": round(savings),
                "upfront_cost_usd": round(cost, -1),
                "rebate_usd": round(rebate, -1),
                "launched_on": launched.isoformat(),
            })
    offers = pd.DataFrame(rows).sample(frac=1.0, random_state=int(rng.integers(0, 2**31))).reset_index(drop=True)
    offers.insert(0, "offer_id", [f"O{i + 1:04d}" for i in range(len(offers))])
    return offers


# --- Latent preferences ------------------------------------------------------------------------


def _customer_features(customers: pd.DataFrame) -> np.ndarray:
    """What a customer's taste is derived from: heating system, income, home age, size, usage, segment."""
    heating = (customers["heating_system"].to_numpy()[:, None] == np.array(HEATING_SYSTEMS)).astype(float)
    income = (customers["income_tier"].to_numpy()[:, None] == np.array(INCOME_TIERS)).astype(float)
    numeric = np.column_stack([
        _zscore(customers["home_age_years"].to_numpy(float)),
        _zscore(np.log(customers["floor_area_sqft"].to_numpy(float))),
        _zscore(np.log(customers["annual_therms"].to_numpy(float))),
        (customers["segment"] == COMMERCIAL).to_numpy(float),
    ])
    return np.column_stack([heating, income, numeric])


def affinity_matrix(rng: np.random.Generator, customers: pd.DataFrame, offers: pd.DataFrame) -> np.ndarray:
    """Standardised customer-by-offer affinity: latent taste, heating fit and what the offer costs the household."""
    features = _customer_features(customers)
    taste = features @ rng.normal(0, 1, (features.shape[1], LATENT_DIM)) / np.sqrt(features.shape[1])
    customer_vectors = taste + CUSTOMER_NOISE * rng.normal(0, 1, taste.shape)

    category_vectors = {c.name: rng.normal(0, 1, LATENT_DIM) for c in CATEGORIES}
    offer_vectors = np.array([category_vectors[c] for c in offers["category"]]) + OFFER_NOISE * rng.normal(
        0, 1, (len(offers), LATENT_DIM)
    )
    latent = customer_vectors @ offer_vectors.T / np.sqrt(LATENT_DIM)

    fit = np.array([[heating_fit(c, h) for c in offers["category"]] for h in HEATING_SYSTEMS])
    heating_index = pd.Index(HEATING_SYSTEMS).get_indexer(customers["heating_system"])
    fit_bonus = 1.0 * np.log(fit[heating_index])

    net_cost = (offers["upfront_cost_usd"] - offers["rebate_usd"]).to_numpy(float)
    budget = customers["income_tier"].map(INCOME_BUDGET_USD).to_numpy(float)
    affordability = -0.5 * np.log1p(net_cost[None, :] / budget[:, None])

    savings_value = offers["annual_therm_savings"].to_numpy(float) * PRICE_PER_THERM_USD
    payback = net_cost / savings_value
    payback_penalty = -0.2 * np.log1p(payback)[None, :]

    return _zscore(latent + fit_bonus + affordability + payback_penalty)


# --- Events ------------------------------------------------------------------------------------


def _click_probability(affinity: np.ndarray) -> np.ndarray:
    """The chance that a customer shown an offer clicks it."""
    return _sigmoid(CLICK_BASE + CLICK_SLOPE * affinity)


def _enrolment_after_click_probability(affinity: np.ndarray) -> np.ndarray:
    return _sigmoid(ENROLL_BASE + ENROLL_SLOPE * affinity)


def _event_days(rng: np.random.Generator, size: int) -> np.ndarray:
    """Days since LOG_START, denser in autumn when heating campaigns run."""
    days = np.arange((LOG_END - LOG_START).days + 1)
    month = (LOG_START.month - 1 + days // 30.4375) % 12  # 0 = September
    weight = 1.0 + 0.5 * np.cos(2 * np.pi * (month - 1.5) / 12)
    return rng.choice(days, size=size, p=weight / weight.sum())


def _exposure_cdf(
    rng: np.random.Generator, customers: pd.DataFrame, offers: pd.DataFrame, affinity: np.ndarray
) -> np.ndarray:
    """Which offer each customer comes across: its popularity skew, tilted a little toward offers that suit them.

    Segments never mix.
    """
    popularity = rng.lognormal(0, POPULARITY_SKEW, affinity.shape[1])
    same_segment = customers["segment"].to_numpy()[:, None] == np.array([offer_segment(c) for c in offers["category"]])
    weight = same_segment * popularity[None, :] * np.exp(EXPOSURE_TARGETING * affinity)
    cdf = weight.cumsum(axis=1)
    return cdf / cdf[:, -1:]


def _draw_offers(rng: np.random.Generator, cdf: np.ndarray, customer: np.ndarray) -> np.ndarray:
    return (cdf[customer] < rng.random(len(customer))[:, None]).sum(axis=1).clip(0, cdf.shape[1] - 1)


def _active_days(customers: pd.DataFrame) -> np.ndarray:
    log_end = pd.Timestamp(LOG_END) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    signup = pd.to_datetime(customers["signup_date"])
    return (log_end - signup.clip(lower=pd.Timestamp(LOG_START))).dt.days.clip(lower=0).to_numpy()


def _available_from(customers: pd.DataFrame, offers: pd.DataFrame, customer: np.ndarray, offer: np.ndarray):
    """A customer cannot act on an offer before it launches or before they signed up."""
    return np.maximum(
        pd.to_datetime(offers["launched_on"]).to_numpy()[offer],
        pd.to_datetime(customers["signup_date"]).to_numpy()[customer],
    )


def _shown_offers(
    rng: np.random.Generator, customers: pd.DataFrame, offers: pd.DataFrame, affinity: np.ndarray, cdf: np.ndarray
) -> pd.DataFrame:
    """Views, the clicks they lead to and the enrolments the clicks lead to. The holdout gets none."""
    activity = rng.lognormal(0, 0.6, len(customers))
    views_expected = VIEWS_PER_CUSTOMER_YEAR * activity * _active_days(customers) / 365.0
    views_per_customer = rng.poisson(views_expected)

    customer = np.repeat(np.arange(len(customers)), views_per_customer)
    offer = _draw_offers(rng, cdf, customer)

    day = _event_days(rng, len(customer))
    seconds = rng.integers(0, 86_400, len(customer))
    view_time = pd.Timestamp(LOG_START) + pd.to_timedelta(day, unit="D") + pd.to_timedelta(seconds, unit="s")
    earliest = _available_from(customers, offers, customer, offer)
    view_time = pd.DatetimeIndex(np.maximum(view_time.to_numpy(), earliest)) + pd.to_timedelta(
        rng.integers(0, 14 * 86_400, len(customer)), unit="s"
    )

    z = affinity[customer, offer]
    clicked = rng.random(len(customer)) < _click_probability(z)
    click_time = view_time + pd.to_timedelta(rng.exponential(1.0, len(customer)), unit="D")
    enrolled = clicked & (rng.random(len(customer)) < _enrolment_after_click_probability(z))
    enroll_time = click_time + pd.to_timedelta(rng.exponential(5.0, len(customer)), unit="D")

    events = pd.concat([
        _events("view", customer, offer, view_time),
        _events("click", customer[clicked], offer[clicked], click_time[clicked]),
        _events("enroll", customer[enrolled], offer[enrolled], enroll_time[enrolled]),
    ])
    holdout = in_holdout(customers["customer_id"])
    return events[~holdout[events["customer"].to_numpy()]]


def _own_enrolments(
    rng: np.random.Generator, customers: pd.DataFrame, offers: pd.DataFrame, cdf: np.ndarray
) -> pd.DataFrame:
    """Enrolments nobody prompted, at the same rate for every customer, in the holdout or not."""
    active_days = _active_days(customers)
    per_customer = rng.poisson(OWN_ENROLMENTS_PER_CUSTOMER_YEAR * active_days / 365.0)
    customer = np.repeat(np.arange(len(customers)), per_customer)
    offer = _draw_offers(rng, cdf, customer)
    log_end = pd.Timestamp(LOG_END) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    seconds_before_end = rng.random(len(customer)) * active_days[customer] * 86_400
    time = log_end - pd.to_timedelta(seconds_before_end.astype(int), unit="s")
    time = pd.DatetimeIndex(np.maximum(time.to_numpy(), _available_from(customers, offers, customer, offer)))
    return _events("enroll", customer, offer, time)


def make_interactions(
    rng: np.random.Generator,
    own_rng: np.random.Generator,
    customers: pd.DataFrame,
    offers: pd.DataFrame,
    affinity: np.ndarray,
) -> pd.DataFrame:
    cdf = _exposure_cdf(rng, customers, offers, affinity)
    events = pd.concat([
        _shown_offers(rng, customers, offers, affinity, cdf),
        _own_enrolments(own_rng, customers, offers, cdf),
    ])
    events = events[events["ts"] < pd.Timestamp(LOG_END) + pd.Timedelta(days=1)]
    events = _drop_after_enrolment(events)
    events = events.sort_values(["ts", "customer", "offer", "event"], kind="stable")
    return pd.DataFrame({
        "customer_id": customers["customer_id"].to_numpy()[events["customer"]],
        "offer_id": offers["offer_id"].to_numpy()[events["offer"]],
        "event": events["event"].to_numpy(),
        "ts": events["ts"].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
    })


def _events(kind: str, customer: np.ndarray, offer: np.ndarray, ts: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"customer": customer, "offer": offer, "event": kind, "ts": ts})


def _drop_after_enrolment(events: pd.DataFrame) -> pd.DataFrame:
    """A customer enrols in an offer once; nothing about that offer happens to them afterwards."""
    ordered = events.sort_values(["customer", "offer", "ts"], kind="stable")
    enrolled_at = ordered["ts"].where(ordered["event"] == "enroll")
    first_enrolment = enrolled_at.groupby([ordered["customer"], ordered["offer"]]).transform("min")
    return ordered[first_enrolment.isna() | (ordered["ts"] <= first_enrolment)]


# --- Entry points ------------------------------------------------------------------------------


def make_world(
    seed: int, n_customers: int = DEFAULT_CUSTOMERS, n_offers: int = DEFAULT_OFFERS
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Customers, offers and interactions for ``seed``; the same arguments always give the same frames."""
    settings = Settings(data_dir=Path("."), seed=seed)
    customers, offers, event_rng, affinity = _people_offers_and_affinity(settings, n_customers, n_offers)
    events = make_interactions(event_rng, _rng(settings, OWN_ENROLMENT_STREAM), customers, offers, affinity)
    return customers, offers, events


def _people_offers_and_affinity(
    settings: Settings, n_customers: int, n_offers: int
) -> tuple[pd.DataFrame, pd.DataFrame, np.random.Generator, np.ndarray]:
    """The part of the world drawn before any event, and the event stream as it stands after drawing it."""
    customers = make_customers(_rng(settings, CUSTOMER_STREAM), n_customers)
    offers = make_offers(_rng(settings, OFFER_STREAM), n_offers)
    event_rng = _rng(settings, EVENT_STREAM)
    return customers, offers, event_rng, affinity_matrix(event_rng, customers, offers)


def true_enrolment_probability(
    seed: int, shown: pd.DataFrame, n_customers: int = DEFAULT_CUSTOMERS, n_offers: int = DEFAULT_OFFERS
) -> np.ndarray:
    """The chance that showing an offer once makes the customer enrol, for each (customer_id, offer_id) row.

    This is the truth behind the recommender's ``enroll_probability``, taken from the probabilities that
    generate the log for ``seed`` and not from the events drawn with them. Enrolments that need no offer
    are not in it, because showing the offer does not cause them.
    """
    settings = Settings(data_dir=Path("."), seed=seed)
    customers, offers, _, affinity = _people_offers_and_affinity(settings, n_customers, n_offers)
    customer = pd.Index(customers["customer_id"]).get_indexer(shown["customer_id"])
    offer = pd.Index(offers["offer_id"]).get_indexer(shown["offer_id"])
    if (customer < 0).any() or (offer < 0).any():
        raise ValueError(f"some shown customers or offers are not in the simulated world of seed {seed}")
    z = affinity[customer, offer]
    return _click_probability(z) * _enrolment_after_click_probability(z)


def generate(settings: Settings, *, n_customers: int = DEFAULT_CUSTOMERS, n_offers: int = DEFAULT_OFFERS) -> list[Path]:
    """Write customers.csv, offers.csv and interactions.csv at their catalog paths."""
    customers, offers, interactions = make_world(settings.seed, n_customers, n_offers)
    written = []
    for name, frame in (("customers", customers), ("offers", offers), ("interactions", interactions)):
        source = SOURCES_BY_NAME[name]
        path = settings.data_dir / source.path
        path.parent.mkdir(parents=True, exist_ok=True)
        frame[list(source.columns)].to_csv(path, index=False)
        written.append(path)
    return written
