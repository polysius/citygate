"""Procedural photos of metal surfaces with class-dependent defects, and the files that list them.

Every photo is 96 x 96 RGB: a brushed or painted base, one defect (or none), then seeded
lighting, tint and sensor noise. The defects differ in colour, edge structure and texture,
which is the structure a visual-search embedder has to pick up. Each photo draws from its
own random stream keyed by (seed, stream, index), so a photo does not depend on the others.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from citygate.core.catalog import SOURCES_BY_NAME
from citygate.core.contracts import DEFECT_CLASSES
from citygate.core.settings import Settings
from citygate.world.fleet import compressor_unit_ids, fleet_frame

PHOTO_SIZE = 96
LIBRARY_PHOTOS_PER_CLASS = 40
AS_OF = date(2026, 8, 31)
INSPECTION_WINDOW_DAYS = 7  # photos are taken in the week before ``AS_OF``
EXTRA_DEFECT_RATE = 0.12  # share of other assets that also carry a defect
IMAGE_DIR = "synthetic/vision/images"

# Random streams, so the library, the inspections and the truth plan never share numbers.
LIBRARY_STREAM, INSPECTION_STREAM, PLAN_STREAM = 1, 2, 3

PAINT_COLOURS = ((70, 100, 150), (80, 130, 95), (165, 170, 175), (225, 220, 205), (95, 100, 105))


def _noise(rng: np.random.Generator, sigma: float) -> np.ndarray:
    """Smooth random field with zero mean and unit spread."""
    field = gaussian_filter(rng.standard_normal((PHOTO_SIZE, PHOTO_SIZE)), sigma, mode="reflect")
    return (field - field.mean()) / (field.std() + 1e-9)


def _smoothstep(values: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((values - low) / (high - low), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _blend(image: np.ndarray, mask: np.ndarray, colour: np.ndarray | tuple) -> np.ndarray:
    return image * (1 - mask[..., None]) + np.asarray(colour, dtype=np.float64) * mask[..., None]


def _brushed_metal(rng: np.random.Generator) -> np.ndarray:
    level = rng.uniform(125, 185)
    streaks = gaussian_filter1d(rng.standard_normal((PHOTO_SIZE, PHOTO_SIZE)), 10, axis=1)
    streaks = streaks / (streaks.std() + 1e-9)
    grey = level + 9 * streaks + 3 * _noise(rng, 6)
    image = np.repeat(grey[..., None], 3, axis=2)
    return image if rng.random() < 0.5 else image.transpose(1, 0, 2)  # grain runs either way


def _painted_metal(rng: np.random.Generator) -> np.ndarray:
    paint = np.asarray(PAINT_COLOURS[rng.integers(len(PAINT_COLOURS))], dtype=np.float64)
    unevenness = 5 * _noise(rng, 10) + 2 * rng.standard_normal((PHOTO_SIZE, PHOTO_SIZE))
    return paint + unevenness[..., None]


def _crack(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mask_image = Image.new("L", (PHOTO_SIZE, PHOTO_SIZE), 0)
    draw = ImageDraw.Draw(mask_image)

    def walk(x: float, y: float, heading: float, steps: int, depth: int) -> None:
        points = [(x, y)]
        for _ in range(steps):
            heading += rng.normal(0, 0.3)
            x, y = x + 1.6 * np.cos(heading), y + 1.6 * np.sin(heading)
            points.append((x, y))
            if depth < 2 and rng.random() < 0.07:
                walk(x, y, heading + rng.choice([-1, 1]) * rng.uniform(0.5, 1.1), steps // 2, depth + 1)
        draw.line(points, fill=255, width=2 if depth == 0 else 1)

    walk(rng.uniform(5, 90), rng.uniform(5, 90), rng.uniform(0, 2 * np.pi), int(rng.integers(40, 70)), 0)
    mask = np.clip(gaussian_filter(np.asarray(mask_image, dtype=np.float64) / 255, 0.6) * 1.8, 0, 1)
    return _blend(image, mask * 0.9, (25, 25, 28))


def _corrosion(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    field = 0.7 * _noise(rng, 4)
    yy, xx = np.mgrid[:PHOTO_SIZE, :PHOTO_SIZE]
    for _ in range(int(rng.integers(2, 5))):
        cx, cy = rng.uniform(10, 86, 2)
        radius = rng.uniform(10, 22)
        field += 1.4 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius**2))
    mask = _smoothstep(field, 0.6, 1.1)
    rust = np.array([150.0, 70.0, 28.0]) * (1 + 0.22 * rng.standard_normal((PHOTO_SIZE, PHOTO_SIZE, 1)))
    return _blend(image, mask * 0.92, rust)


def _pitting(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mask_image = Image.new("L", (PHOTO_SIZE, PHOTO_SIZE), 0)
    draw = ImageDraw.Draw(mask_image)
    for _ in range(int(rng.integers(2, 5))):
        centre = rng.uniform(15, 81, 2)
        for _ in range(int(rng.integers(12, 30))):
            x, y = centre + rng.normal(0, 7, 2)
            r = rng.uniform(0.8, 1.9)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
    mask = np.clip(gaussian_filter(np.asarray(mask_image, dtype=np.float64) / 255, 0.5) * 1.5, 0, 1)
    return _blend(image, mask * 0.85, (35, 33, 32))


def _coating_loss(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    edge = 0.8 * _noise(rng, 9) + 0.35 * _noise(rng, 2)
    mask = _smoothstep(edge, 0.35, 0.5)  # roughly a fifth to a third of the surface
    streaks = gaussian_filter1d(rng.standard_normal((PHOTO_SIZE, PHOTO_SIZE)), 8, axis=1)
    bare = 170 + 12 * streaks / (streaks.std() + 1e-9)
    return image * (1 - mask[..., None]) + bare[..., None] * mask[..., None]


def _hotspot(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[:PHOTO_SIZE, :PHOTO_SIZE]
    cx, cy = rng.uniform(26, 70, 2)
    radius = rng.uniform(20, 34)
    distance = np.hypot(xx - cx, yy - cy) / radius * (1 + 0.18 * _noise(rng, 7))
    heat = np.clip(1 - distance, 0, 1)
    blue, straw = np.array([70.0, 90.0, 175.0]), np.array([218.0, 188.0, 100.0])
    ramp = np.clip(distance * 1.5, 0, 1)[..., None]  # blue core, straw rim
    alpha = (0.8 * np.sqrt(heat))[..., None]
    return image * (1 - alpha) + (blue * (1 - ramp) + straw * ramp) * alpha


DEFECT_PAINTERS = {
    "clean": lambda image, rng: image,
    "crack": _crack,
    "corrosion": _corrosion,
    "pitting": _pitting,
    "coating_loss": _coating_loss,
    "hotspot": _hotspot,
}


def _light_and_expose(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    angle = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[:PHOTO_SIZE, :PHOTO_SIZE] / (PHOTO_SIZE - 1) - 0.5
    ramp = np.cos(angle) * xx + np.sin(angle) * yy
    light = rng.uniform(0.85, 1.1) * (1 + rng.uniform(0.1, 0.35) * ramp * 2)
    tint = 1 + rng.uniform(-0.05, 0.05, 3)
    noisy = image * light[..., None] * tint + rng.normal(0, rng.uniform(2, 6), image.shape)
    return np.clip(noisy, 0, 255)


def render(defect: str, rng: np.random.Generator) -> Image.Image:
    """One photo of a metal surface showing ``defect`` (or none, for ``clean``)."""
    if defect not in DEFECT_PAINTERS:
        raise ValueError(f"unknown defect class {defect!r}")
    painted = defect == "coating_loss" or rng.random() < 0.5  # coating loss needs paint to lose
    base = _painted_metal(rng) if painted else _brushed_metal(rng)
    image = _light_and_expose(DEFECT_PAINTERS[defect](base, rng), rng)
    return Image.fromarray(image.round().astype(np.uint8), "RGB")


def _photo_rng(seed: int, stream: int, index: int) -> np.random.Generator:
    return np.random.default_rng([seed, stream, index])


def _plan_inspections(seed: int) -> pd.DataFrame:
    """Which defect each asset shows, and how many photos were taken of it.

    Most assets are clean. One compressor unit always carries a crack and one LNG plant
    always carries corrosion, so the demo has a repair to derate around.
    """
    rng = np.random.default_rng([seed, PLAN_STREAM])
    assets = fleet_frame()
    cracked = str(rng.choice(compressor_unit_ids()))
    corroded = str(rng.choice(sorted(assets.loc[assets["kind"] == "lng_peaking", "asset_id"])))
    defects = [c for c in DEFECT_CLASSES if c != "clean"]
    rows = []
    for asset_id in assets["asset_id"]:
        if asset_id == cracked:
            defect = "crack"
        elif asset_id == corroded:
            defect = "corrosion"
        elif rng.random() < EXTRA_DEFECT_RATE:
            defect = str(rng.choice(defects))
        else:
            defect = "clean"
        photos = int(rng.integers(1, 3))
        taken = [AS_OF - timedelta(days=int(rng.integers(1, INSPECTION_WINDOW_DAYS + 1))) for _ in range(photos)]
        rows.extend({"asset_id": asset_id, "true_class": defect, "taken_on": day} for day in taken)
    return pd.DataFrame(rows)


def _write_photo(image: Image.Image, settings: Settings, relative: str) -> None:
    path = settings.resolve(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", compress_level=6)


def generate(settings: Settings) -> list[Path]:
    """Write the defect library, the inspection photos and their truth. Returns the three CSV paths."""
    seed = settings.seed

    library_rows = []
    for label_index, label in enumerate(DEFECT_CLASSES):
        for n in range(LIBRARY_PHOTOS_PER_CLASS):
            image_id = f"lib-{label}-{n:03d}"
            relative = f"{IMAGE_DIR}/{image_id}.png"
            index = label_index * LIBRARY_PHOTOS_PER_CLASS + n
            _write_photo(render(label, _photo_rng(seed, LIBRARY_STREAM, index)), settings, relative)
            library_rows.append({"image_id": image_id, "label": label, "path": relative})

    plan = _plan_inspections(seed)
    inspection_rows, truth_rows = [], []
    for index, row in enumerate(plan.itertuples()):
        image_id = f"insp-{index + 1:04d}"
        relative = f"{IMAGE_DIR}/{image_id}.png"
        _write_photo(render(row.true_class, _photo_rng(seed, INSPECTION_STREAM, index)), settings, relative)
        inspection_rows.append({
            "image_id": image_id, "asset_id": row.asset_id, "taken_on": row.taken_on.isoformat(), "path": relative,
        })
        truth_rows.append({"image_id": image_id, "true_class": row.true_class})

    tables = {
        "defect_library": library_rows,
        "inspections": inspection_rows,
        "inspection_truth": truth_rows,
    }
    written = []
    for name, rows in tables.items():
        source = SOURCES_BY_NAME[name]
        path = settings.resolve(source.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=list(source.columns)).to_csv(path, index=False, lineterminator="\n")
        written.append(path)
    return written
