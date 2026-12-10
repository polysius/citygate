import hashlib
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from citygate.core.catalog import SOURCES_BY_NAME
from citygate.core.contracts import DEFECT_CLASSES
from citygate.core.settings import Settings
from citygate.vision import synth
from citygate.world.fleet import compressor_unit_ids, fleet_frame


def fingerprint(root) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def test_the_same_seed_writes_the_same_bytes(tmp_path):
    for name in ("a", "b"):
        synth.generate(Settings(data_dir=tmp_path / name, seed=3))

    assert fingerprint(tmp_path / "a") == fingerprint(tmp_path / "b")


def test_a_different_seed_writes_different_photos(tmp_path):
    synth.generate(Settings(data_dir=tmp_path / "a", seed=3))
    synth.generate(Settings(data_dir=tmp_path / "b", seed=4))

    assert fingerprint(tmp_path / "a") != fingerprint(tmp_path / "b")


def test_sources_have_exactly_the_catalog_columns_and_paths(world):
    for name, frame in (("inspections", world.inspections), ("defect_library", world.library),
                        ("inspection_truth", world.truth)):
        source = SOURCES_BY_NAME[name]
        assert world.settings.resolve(source.path).exists()
        assert tuple(frame.columns) == source.columns


def test_every_listed_photo_exists_and_is_a_96_pixel_rgb_png(world):
    for relative in [*world.library["path"], *world.inspections["path"]]:
        with Image.open(world.settings.resolve(relative)) as photo:
            assert photo.size == (96, 96)
            assert photo.mode == "RGB"


def test_the_library_has_forty_photos_of_every_class(world):
    assert set(world.library["label"]) == set(DEFECT_CLASSES)
    assert (world.library["label"].value_counts() == synth.LIBRARY_PHOTOS_PER_CLASS).all()


def test_each_asset_has_one_or_two_photos_taken_in_the_week_before_the_plan(world):
    per_asset = world.inspections.groupby("asset_id").size()
    assert set(per_asset.index) == set(fleet_frame()["asset_id"])
    assert per_asset.between(1, 2).all()
    taken = pd.to_datetime(world.inspections["taken_on"]).dt.date
    assert taken.between(date(2026, 8, 31) - timedelta(days=7), date(2026, 8, 30)).all()


def test_most_assets_are_clean_but_a_compressor_has_a_crack_and_an_lng_plant_corrosion(world):
    truth = world.inspections.merge(world.truth, on="image_id").drop_duplicates("asset_id")
    defect_of = dict(zip(truth["asset_id"], truth["true_class"], strict=True))

    assert (truth["true_class"] == "clean").sum() > len(truth) / 2
    assert any(defect_of[unit] == "crack" for unit in compressor_unit_ids())
    assert any(defect_of[plant] == "corrosion" for plant in ("LNG-A", "LNG-B"))


@pytest.mark.parametrize("seed", [1, 2, 5, 8])
def test_the_crack_and_the_corrosion_are_planted_for_every_seed(tmp_path, seed):
    plan = synth._plan_inspections(seed)

    assert plan[plan["asset_id"].isin(compressor_unit_ids())]["true_class"].eq("crack").any()
    assert plan[plan["asset_id"].isin(["LNG-A", "LNG-B"])]["true_class"].eq("corrosion").any()


def test_render_is_a_pure_function_of_the_random_stream():
    first = np.asarray(synth.render("crack", np.random.default_rng(5)))
    again = np.asarray(synth.render("crack", np.random.default_rng(5)))

    assert (first == again).all()


def test_defects_change_the_photo_the_way_their_class_says():
    rng = lambda: np.random.default_rng(11)  # noqa: E731  the same surface for every class
    clean = np.asarray(synth.render("clean", rng()), dtype=float)
    rust = np.asarray(synth.render("corrosion", rng()), dtype=float)

    orange = (rust[..., 0] - rust[..., 2]) > 60  # red well above blue
    assert orange.mean() > 0.03
    assert ((clean[..., 0] - clean[..., 2]) > 60).mean() == 0


def test_an_unknown_class_is_refused():
    with pytest.raises(ValueError, match="unknown defect class"):
        synth.render("dent", np.random.default_rng(0))
