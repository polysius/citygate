"""Turn photos into vectors. Every embedder has a ``name`` and ``encode_images``.

``HandcraftedEmbedder`` is the default: numpy only, no download, no GPU. Its feature blocks were
chosen with the synthetic defects in mind, so it is measured against two baselines that were not:
``RawPixelEmbedder`` and ``ColourHistogramEmbedder``. ``ClipEmbedder`` is optional and needs the ``clip`` extra.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from citygate.vision.index import l2_normalize
from citygate.vision.preprocess import PreprocessConfig, preprocess

PHOTO_SIZE = 96
# Scale to [0, 1] without shifting, so descriptors see plain pixel intensities.
_PLAIN_PIXELS = PreprocessConfig(
    shortest_edge=PHOTO_SIZE, crop_size=PHOTO_SIZE, resample=Image.Resampling.BICUBIC,
    mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0),
)

LIGHTING_SIGMA = 10  # pixels; lighting varies over the whole photo, defects over a smaller part
DEVIATION_THRESHOLD = 50.0  # RGB distance from the surface colour that counts as "not the surface"
HUE_BINS, SATURATION_BINS, VALUE_BINS = 12, 4, 4
ORIENTATION_BINS = 9
GRADIENT_STRENGTH_EDGES = (0.01, 0.03, 0.08)  # split weak texture from edges and cracks
COHERENCE_SIGMA = 4  # pixels over which gradient directions are compared
COHERENCE_STRENGTH_EDGES = (0.0005, 0.003)
COHERENCE_BINS = 5
THUMBNAIL_SIZE = 8
THUMBNAIL_WEIGHT = 0.15  # the thumbnail depends on where a defect sits, so it only gets a small say


class Embedder(Protocol):
    name: str

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """One row per image, shape (n, dim)."""
        ...


def _unit_block(block: np.ndarray) -> np.ndarray:
    """Square-root then L2-normalise, so one large bin cannot dominate the whole descriptor."""
    return l2_normalize(np.sqrt(np.clip(block, 0, None))[None, :])[0]


def flat_field(rgb: np.ndarray) -> np.ndarray:
    """Divide out slow lighting so the same surface looks the same under any light.

    Without this the base metal and the lighting dominate every descriptor, and photos
    cluster by surface type instead of by defect.
    """
    gain = gaussian_filter(rgb.mean(axis=2), LIGHTING_SIGMA, mode="reflect")
    return rgb / (gain / gain.mean())[..., None]


def _colour_counts(pixels: np.ndarray, bins: tuple[int, int, int]) -> np.ndarray:
    """Count 8-bit three-channel pixels, shape (n, 3), in equal bins per channel; flattened."""
    first, second, third = (pixels[:, channel].astype(np.int64) * count // 256 for channel, count in enumerate(bins))
    cell = (first * bins[1] + second) * bins[2] + third
    return np.bincount(cell, minlength=bins[0] * bins[1] * bins[2])


def deviation_colour_histogram(flat: np.ndarray) -> np.ndarray:
    """HSV histogram of the pixels that differ from the surface colour, plus the share that does not.

    A bare surface puts everything in the last bin; rust, heat tint, bare metal under lost
    paint and dark cracks or pits each fill their own hue, saturation and value bins.
    """
    surface = np.median(flat.reshape(-1, 3), axis=0)
    deviating = np.linalg.norm(flat - surface, axis=2) > DEVIATION_THRESHOLD
    bins = (HUE_BINS, SATURATION_BINS, VALUE_BINS)
    counts = np.zeros(HUE_BINS * SATURATION_BINS * VALUE_BINS)
    if deviating.any():
        photo = Image.fromarray(np.clip(flat, 0, 255).astype(np.uint8)).convert("HSV")
        counts = _colour_counts(np.asarray(photo)[deviating], bins)
    return np.append(counts / deviating.size, 1 - deviating.mean())


def smoothed_gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(gy, gx)`` of a lightly blurred photo: what both gradient histograms read."""
    gy, gx = np.gradient(gaussian_filter(gray, 0.8))
    return gy, gx


def _joint_counts(row_bin: np.ndarray, column_bin: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """How many pixels fall in each (row bin, column bin) pair, flattened row by row."""
    rows, columns = shape
    return np.bincount((row_bin * columns + column_bin).ravel(), minlength=rows * columns)


def gradient_orientation_histogram(gy: np.ndarray, gx: np.ndarray) -> np.ndarray:
    """HOG-like: counts of gradient direction by gradient strength, over the whole photo.

    Brushed grain, thin cracks, round pits and blotch edges leave different mixes of direction
    and strength. The histogram is global because a defect can sit anywhere in the photo.
    """
    strength_bin = np.digitize(np.hypot(gx, gy), GRADIENT_STRENGTH_EDGES)
    orientation = np.mod(np.arctan2(gy, gx), np.pi)  # a line and its reverse look the same
    orientation_bin = np.minimum((orientation / np.pi * ORIENTATION_BINS).astype(int), ORIENTATION_BINS - 1)
    counts = _joint_counts(strength_bin, orientation_bin, (len(GRADIENT_STRENGTH_EDGES) + 1, ORIENTATION_BINS))
    return counts / gx.size


def line_coherence_histogram(gy: np.ndarray, gx: np.ndarray) -> np.ndarray:
    """Counts of how consistently gradients point one way nearby, by local gradient energy.

    A thin crack keeps one direction along its length (coherence near 1); round pits and
    plain surface do not. Orientation histograms alone confuse the two.
    """
    jxx, jyy, jxy = (gaussian_filter(a, COHERENCE_SIGMA) for a in (gx * gx, gy * gy, gx * gy))
    energy = jxx + jyy
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy**2) / (energy + 1e-9)
    energy_bin = np.digitize(energy, COHERENCE_STRENGTH_EDGES)
    coherence_bin = np.minimum((coherence * COHERENCE_BINS).astype(int), COHERENCE_BINS - 1)
    counts = _joint_counts(energy_bin, coherence_bin, (len(COHERENCE_STRENGTH_EDGES) + 1, COHERENCE_BINS))
    return counts / gx.size


def _uniform_pattern_table() -> np.ndarray:
    """Map each 8-bit local pattern to its class: ones-count for patterns with at most two
    0/1 transitions around the ring (flat, edge, corner, spot), and one shared class for the rest."""
    table = np.zeros(256, dtype=np.int64)
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        table[code] = sum(bits) if transitions <= 2 else 9
    return table


_PATTERN_CLASS = _uniform_pattern_table()


def local_binary_pattern_histogram(gray: np.ndarray) -> np.ndarray:
    """Histogram of rotation-invariant uniform local binary patterns: describes fine texture.

    The photo is lightly blurred first, otherwise sensor noise decides every pattern.
    """
    gray = gaussian_filter(gray, 1.0)
    centre = gray[1:-1, 1:-1]
    ring = (
        gray[:-2, :-2], gray[:-2, 1:-1], gray[:-2, 2:], gray[1:-1, 2:],
        gray[2:, 2:], gray[2:, 1:-1], gray[2:, :-2], gray[1:-1, :-2],
    )
    code = np.zeros(centre.shape, dtype=np.int64)
    for bit, neighbour in enumerate(ring):
        code |= (neighbour >= centre).astype(np.int64) << bit
    return np.bincount(_PATTERN_CLASS[code].ravel(), minlength=10) / code.size


def grayscale_thumbnail(gray: np.ndarray) -> np.ndarray:
    """A tiny grayscale copy with its mean removed: coarse layout of dark and light areas."""
    photo = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
    thumb = np.asarray(photo.resize((THUMBNAIL_SIZE, THUMBNAIL_SIZE), Image.Resampling.BOX), dtype=np.float64)
    return (thumb - thumb.mean()).ravel() / 255.0


class HandcraftedEmbedder:
    """Colour, gradient direction and coherence, texture and coarse layout of a lighting-corrected photo.

    Each block is normalised, the thumbnail is down-weighted, and the whole is L2-normalised.
    """

    name = "handcrafted"

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        return np.stack([self._encode(image) for image in images])

    def _encode(self, image: Image.Image) -> np.ndarray:
        rgb = preprocess(image, _PLAIN_PIXELS).transpose(1, 2, 0).astype(np.float64) * 255.0
        flat = flat_field(rgb)
        gray = flat.mean(axis=2)
        gy, gx = smoothed_gradients(gray / 255.0)
        blocks = (
            _unit_block(deviation_colour_histogram(flat)),
            _unit_block(gradient_orientation_histogram(gy, gx)),
            _unit_block(line_coherence_histogram(gy, gx)),
            _unit_block(local_binary_pattern_histogram(gray)),
            THUMBNAIL_WEIGHT * l2_normalize(grayscale_thumbnail(gray)[None, :])[0],
        )
        return l2_normalize(np.concatenate(blocks)[None, :])[0]


class RawPixelEmbedder:
    """Baseline: a small RGB copy of the photo, flattened. Cosine similarity of raw pixels."""

    name = "raw_pixel"
    SIZE = 32

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        small = [
            np.asarray(image.convert("RGB").resize((self.SIZE, self.SIZE), Image.Resampling.BOX), dtype=np.float64)
            for image in images
        ]
        return l2_normalize(np.stack(small).reshape(len(small), -1) / 255.0)


class ColourHistogramEmbedder:
    """Baseline: the share of the photo's pixels in each cell of a coarse RGB cube.

    A textbook image descriptor with no knowledge of the photos: no lighting correction, no
    surface model and no defect shapes.
    """

    name = "colour_histogram"
    BINS_PER_CHANNEL = 8

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        return np.stack([self._encode(image) for image in images])

    def _encode(self, image: Image.Image) -> np.ndarray:
        pixels = np.asarray(image.convert("RGB")).reshape(-1, 3)
        return _unit_block(_colour_counts(pixels, (self.BINS_PER_CHANNEL,) * 3).astype(np.float64))


class ClipEmbedder:
    """Pretrained CLIP image embeddings. Needs ``pip install citygate[clip]`` and the model weights."""

    MODEL = "openai/clip-vit-base-patch32"
    name = "clip"

    def __init__(self, model_name: str = MODEL):
        # Imported here so the default install never needs torch.
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self._model = CLIPModel.from_pretrained(model_name).eval()
        self._processor = CLIPProcessor.from_pretrained(model_name)

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        inputs = self._processor(images=[image.convert("RGB") for image in images], return_tensors="pt")
        with self._torch.no_grad():
            features = self._model.get_image_features(**inputs)
        return l2_normalize(features.numpy().astype(np.float64))
