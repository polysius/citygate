"""The vision.inspect node: classify every inspection photo against the labelled defect library."""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from citygate.core.contracts import InspectionFindings
from citygate.core.settings import Settings
from citygate.graph.model import NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin
from citygate.vision.classify import VOTE_NEIGHBOURS, classify, leave_one_out
from citygate.vision.embedders import ColourHistogramEmbedder, Embedder, HandcraftedEmbedder, RawPixelEmbedder


def _load_photos(settings: Settings, paths: pd.Series) -> list[Image.Image]:
    photos = []
    for relative in paths:
        with Image.open(settings.resolve(relative)) as photo:
            photos.append(photo.convert("RGB"))
    return photos


def inspect_photos(
    inspections: pd.DataFrame, library: pd.DataFrame, settings: Settings,
    embedders: tuple[Embedder, ...] = (HandcraftedEmbedder(), RawPixelEmbedder(), ColourHistogramEmbedder()),
) -> InspectionFindings:
    """Classify with the first embedder; score every embedder by leave-one-out on the library."""
    library_photos = _load_photos(settings, library["path"])
    labels = library["label"].tolist()

    metric_rows = []
    library_vectors = {}
    for embedder in embedders:
        library_vectors[embedder.name] = embedder.encode_images(library_photos)
        recall, mean_ap = leave_one_out(library_vectors[embedder.name], labels)
        metric_rows.append({"embedder": embedder.name, "recall_at_1": recall, "mean_ap": mean_ap})

    default = embedders[0]
    queries = default.encode_images(_load_photos(settings, inspections["path"]))
    votes = classify(queries, library_vectors[default.name], labels, k=VOTE_NEIGHBOURS)
    frame = pd.DataFrame({
        "image_id": inspections["image_id"].to_numpy(),
        "asset_id": inspections["asset_id"].to_numpy(),
        "predicted_class": [v.label for v in votes],
        "confidence": np.array([v.confidence for v in votes], dtype=float),
    })
    return InspectionFindings(frame=frame, metrics=pd.DataFrame(metric_rows))


def _run(ctx) -> None:
    ctx.input("lakehouse")  # records lineage and fails if the build has not run; the tables come from the warehouse
    warehouse = ctx.run.warehouse
    inspections = warehouse.query("SELECT image_id, asset_id, taken_on, path FROM fct_inspections ORDER BY image_id")
    library = warehouse.query("SELECT image_id, label, path FROM dim_defect_library ORDER BY image_id")
    ctx.set("findings", inspect_photos(inspections, library, ctx.run.settings))


def register(registry: NodeRegistry) -> None:
    registry.register(NodeDescription(
        id="vision.inspect",
        title="Inspect asset photos",
        category="Vision",
        tooltip="Classify each inspection photo by a vote of its five most similar labelled defect photos.",
        kind=NodeKind.ACTION,
        inputs=(exec_in(), pin("lakehouse", "LakehouseBuild")),
        outputs=(exec_out(), pin("findings", "InspectionFindings")),
        run=_run,
    ))
