"""Turn a PIL image into a normalised channel-first array, using only PIL and numpy.

Resize the short side, centre-crop a square, scale to [0, 1] and normalise with a mean
and standard deviation. The serving path must not import transformers, so this is the
one place pixels become arrays for the numpy embedders.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image

# The resize makes the long side ``shortest_edge * long / short`` pixels, so a very thin
# image would become enormous before it is cropped: a 20000 x 1 image becomes
# 4,480,000 x 224 pixels, several gigabytes. No real photo is anywhere near this thin.
MAX_ASPECT_RATIO = 100


class UnsupportedImageError(ValueError):
    """The image cannot be preprocessed, so a caller can report it as bad input."""


@dataclass(frozen=True)
class PreprocessConfig:
    shortest_edge: int
    crop_size: int
    resample: int  # a PIL resampling filter, 3 is bicubic
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


def preprocess(image: Image.Image, config: PreprocessConfig) -> np.ndarray:
    """Return a (3, crop, crop) float32 array for one image.

    Raises ``UnsupportedImageError`` for an image more than ``MAX_ASPECT_RATIO`` times longer
    than it is wide.
    """
    width, height = image.size
    short, long = min(width, height), max(width, height)
    if long > MAX_ASPECT_RATIO * short:
        raise UnsupportedImageError(
            f"image is {width} x {height}; the long side may be at most "
            f"{MAX_ASPECT_RATIO} times the short side"
        )
    image = image.convert("RGB")
    new_short = config.shortest_edge
    new_long = int(config.shortest_edge * long / short)  # rounds down, like the HF processor
    new_size = (new_short, new_long) if width <= height else (new_long, new_short)
    image = image.resize(new_size, resample=config.resample)

    width, height = image.size
    left = (width - config.crop_size) // 2
    top = (height - config.crop_size) // 2
    image = image.crop((left, top, left + config.crop_size, top + config.crop_size))

    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (pixels - np.asarray(config.mean, dtype=np.float32)) / np.asarray(
        config.std, dtype=np.float32
    )
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))
