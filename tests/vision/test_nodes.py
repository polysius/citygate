import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import DEFECT_CLASSES, InspectionFindings
from citygate.graph.model import NodeRegistry
from citygate.graph.testing import run_node
from citygate.vision import synth
from citygate.vision.nodes import register
from tests.timing import stopwatch


@pytest.fixture
def description():
    registry = NodeRegistry()
    register(registry)
    return registry.find("vision.inspect")


def inspect(description, run):
    return run_node(description, run, inputs={"lakehouse": None})["findings"]


def test_the_node_has_the_pins_the_graph_expects(description):
    assert [p.name for p in description.inputs] == ["exec", "lakehouse"]
    assert [p.name for p in description.outputs] == ["then", "findings"]
    assert description.outputs[1].type == "InspectionFindings"


def test_findings_cover_every_photo_and_report_the_default_and_both_baselines(description, vision_run):
    findings = inspect(description, vision_run)

    assert isinstance(findings, InspectionFindings)
    inspections = vision_run.warehouse.query("SELECT * FROM fct_inspections")
    assert sorted(findings.frame["image_id"]) == sorted(inspections["image_id"])
    assert set(findings.frame["predicted_class"]) <= set(DEFECT_CLASSES)
    assert findings.frame["confidence"].between(0, 1).all()
    assert findings.metrics["embedder"].tolist() == ["handcrafted", "raw_pixel", "colour_histogram"]
    recall = findings.metrics.set_index("embedder")["recall_at_1"]
    # The colour histogram is the fair comparison: it knows nothing about the photos and still does far
    # better than raw pixels.
    assert recall["handcrafted"] > recall["colour_histogram"] > recall["raw_pixel"] + 0.2
    assert "art_inspection_findings" in vision_run.warehouse.tables()


def test_swapping_one_photo_for_a_crack_makes_that_asset_a_crack(description, vision_run):
    before = inspect(description, vision_run).frame
    truth = vision_run.warehouse.query("SELECT * FROM eval_inspection_truth")
    clean_photos = before.merge(truth, on="image_id").query("true_class == 'clean' and predicted_class == 'clean'")
    target = clean_photos.iloc[0]
    path = vision_run.warehouse.query(
        "SELECT path FROM fct_inspections WHERE image_id = ?", [target["image_id"]])["path"].iloc[0]

    # A new crack photo from a stream no library or inspection photo uses.
    synth.render("crack", np.random.default_rng([999, 9, 9])).save(vision_run.settings.resolve(path))
    after = inspect(description, vision_run).frame

    changed = after.set_index("image_id").loc[target["image_id"]]
    assert changed["asset_id"] == target["asset_id"]
    assert changed["predicted_class"] == "crack"
    other = pd.concat([before, after]).drop_duplicates(["image_id", "predicted_class"], keep=False)
    assert set(other["image_id"]) == {target["image_id"]}  # no other photo moved


def test_generation_and_inspection_fit_the_time_budget(description, vision_run):
    # vision_run already generated; time a second full generation and a node run together.
    with stopwatch() as timing:
        synth.generate(vision_run.settings)
        inspect(description, vision_run)

    # Both steps took 2.4 s of CPU when this budget was set; about 3 times that.
    assert timing.cpu_seconds < 7.5
