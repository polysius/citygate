"""Saving progress as JSON, atomically, and reading it back without ever failing."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

from citygate.academy.progress import Progress, progress_to_json, sanitize_progress
from citygate.core.settings import Settings


def progress_path(settings: Settings) -> Path:
    return settings.data_dir / "academy" / "progress.json"


def load_progress(path: Path, today: date) -> Progress:
    """Saved progress, or a fresh start when the file is missing, unreadable or not JSON."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):  # unreadable, not JSON, or nested too deeply to parse
        return Progress()
    return sanitize_progress(saved, today)


def save_progress(path: Path, progress: Progress) -> None:
    """Write to a temporary file beside the target, then swap it in, so a crash never leaves half a save."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(progress_to_json(progress), indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)
