import pandas as pd
import pytest

from citygate.core.catalog import SOURCES_BY_NAME
from citygate.core.contracts import DEFECT_CLASSES
from citygate.docs.parser import parse_filing
from citygate.docs.synth import REPAIR_INTERVAL_DAYS, generate
from citygate.world.fleet import FILED_SUPPLY_TERMS


def read_html(settings, doc_id: str) -> str:
    return (settings.synthetic_dir / "docs" / "files" / f"{doc_id}.html").read_text(encoding="utf-8")


def test_the_documents_table_has_the_catalog_columns_and_four_filings(settings):
    generate(settings)

    frame = pd.read_csv(settings.resolve(SOURCES_BY_NAME["documents"].path))

    assert list(frame.columns) == list(SOURCES_BY_NAME["documents"].columns)
    assert set(frame["doc_id"]) == {"gas-supply-plan", "rate-case", "inspection-standard", "efficiency-programs"}
    assert all(settings.resolve(path).is_file() for path in frame["path"])


def test_generating_twice_writes_the_same_bytes(tmp_path):
    from citygate.core.settings import Settings

    first, second = Settings(data_dir=tmp_path / "a"), Settings(data_dir=tmp_path / "b")
    generate(first)
    generate(second)

    assert read_html(first, "gas-supply-plan") == read_html(second, "gas-supply-plan")


def test_the_supply_terms_table_is_on_a_page_of_its_own_after_the_opening_pages(settings):
    generate(settings)

    document = parse_filing(read_html(settings, "gas-supply-plan"))

    table = document.of_kind("table")[0]
    assert table.page == 4
    assert {b.page for b in document.blocks if b.page == table.page and b.kind != "table"} == {4}
    assert [b.text for b in document.blocks if b.page == 4 and b.kind == "heading"] == [
        "Item 3. Contracted resources"
    ]
    assert len(table.rows) == len(FILED_SUPPLY_TERMS) + 1  # the header row


def test_the_plan_flags_the_estuary_plant_as_low_ground(settings):
    generate(settings)

    text = " ".join(b.text for b in parse_filing(read_html(settings, "gas-supply-plan")).blocks)

    assert "(LNG-A) sits on low ground near the coast" in text


def test_the_inspection_standard_states_each_repair_interval_in_prose(settings):
    generate(settings)

    text = " ".join(b.text for b in parse_filing(read_html(settings, "inspection-standard")).blocks)

    assert set(REPAIR_INTERVAL_DAYS) == set(DEFECT_CLASSES)
    assert REPAIR_INTERVAL_DAYS == {
        "clean": 0, "coating_loss": 3, "pitting": 7, "corrosion": 14, "hotspot": 10, "crack": 30,
    }
    for defect_class, days in REPAIR_INTERVAL_DAYS.items():
        phrase = f"repaired within {days} days" if days else "repair interval is 0 days"
        assert phrase in text, defect_class


def test_an_unknown_override_is_rejected(settings):
    with pytest.raises(ValueError, match="made_up_term"):
        generate(settings, supply_terms={"made_up_term": 1.0})
