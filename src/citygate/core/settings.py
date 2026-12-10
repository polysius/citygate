"""Where citygate keeps its data, and the seed every generator starts from."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SEED = 7


def _repo_root() -> Path:
    # src/citygate/core/settings.py -> repo root
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    seed: int = DEFAULT_SEED

    @classmethod
    def from_env(cls) -> Settings:
        """Read CITYGATE_DATA_DIR and CITYGATE_SEED, defaulting to the repo's data folder and seed 7."""
        data_dir = Path(os.environ.get("CITYGATE_DATA_DIR", _repo_root() / "data"))
        seed = int(os.environ.get("CITYGATE_SEED", DEFAULT_SEED))
        return cls(data_dir=data_dir.resolve(), seed=seed)

    @property
    def real_dir(self) -> Path:
        return self.data_dir / "real"

    @property
    def synthetic_dir(self) -> Path:
        return self.data_dir / "synthetic"

    @property
    def warehouse_path(self) -> Path:
        return self.data_dir / "warehouse" / "citygate.duckdb"

    @property
    def out_dir(self) -> Path:
        return self.data_dir / "out"

    def resolve(self, relative: str) -> Path:
        """A path stored in a table or source, relative to the data directory."""
        return self.data_dir / relative
