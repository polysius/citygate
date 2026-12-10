"""Search a gallery with one query image: embed it, then look up its nearest gallery items."""

from dataclasses import dataclass

from PIL import Image

from citygate.vision.embedders import Embedder
from citygate.vision.index import GalleryIndex


@dataclass
class Match:
    rank: int
    score: float  # cosine similarity, 1.0 is identical
    label: str  # the defect class the gallery photo shows
    image: str  # id of the gallery photo


@dataclass
class GalleryItems:
    images: list[str]
    labels: list[str]


class Searcher:
    """An embedder plus a gallery of labelled photos."""

    def __init__(self, embedder: Embedder, index: GalleryIndex, items: GalleryItems):
        if index.size != len(items.images):
            raise ValueError(f"index has {index.size} vectors but {len(items.images)} items")
        self.embedder = embedder
        self.index = index
        self.items = items

    @classmethod
    def from_images(cls, embedder: Embedder, images: list[Image.Image], items: GalleryItems) -> "Searcher":
        return cls(embedder, GalleryIndex(embedder.encode_images(images)), items)

    @property
    def gallery_size(self) -> int:
        return self.index.size

    def search(self, image: Image.Image, k: int) -> list[Match]:
        """The ``k`` gallery items most similar to the image, best first."""
        scores, ids = self.index.search(self.embedder.encode_images([image]), k)
        return [
            Match(rank=rank, score=float(score), label=self.items.labels[item], image=self.items.images[item])
            for rank, (score, item) in enumerate(zip(scores[0], ids[0], strict=True), start=1)
        ]
