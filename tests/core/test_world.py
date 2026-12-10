import pandas as pd

from citygate.core.catalog import SOURCES, SOURCES_BY_NAME, Provenance
from citygate.core.settings import Settings
from citygate.world.fleet import compressor_unit_ids, fleet_frame, generate


def test_fleet_shares_add_up_per_resource():
    shares = fleet_frame().groupby("resource")["capacity_share"].sum()
    assert shares.round(6).to_dict() == {"peaking": 1.0, "pipeline": 1.0, "storage": 1.0}


def test_the_estuary_plant_is_the_lowest_dry_site():
    fleet = fleet_frame().set_index("asset_id")
    assert 0 < fleet.loc["LNG-A", "elevation_m"] < 1.5
    assert fleet["elevation_m"].idxmin() == "LNG-A"


def test_compressor_unit_ids_match_the_fleet():
    fleet = fleet_frame()
    assert compressor_unit_ids() == fleet.loc[fleet["kind"] == "compressor_unit", "asset_id"].tolist()


def test_real_sources_are_committed_with_the_columns_the_catalog_states():
    settings = Settings.from_env()
    for source in SOURCES:
        if source.provenance is Provenance.REAL:
            header = pd.read_csv(settings.resolve(source.path), nrows=0).columns
            assert tuple(header) == source.columns, source.name


def test_fleet_generator_writes_the_assets_source(tmp_path):
    (path,) = generate(Settings(data_dir=tmp_path))
    assert path == tmp_path / SOURCES_BY_NAME["assets"].path
    assert tuple(pd.read_csv(path).columns) == SOURCES_BY_NAME["assets"].columns
