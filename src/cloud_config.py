"""Cloud-friendly defaults without changing the local Windows defaults."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def env_path(name: str, fallback: str | Path) -> Path:
    """Return a path from an environment variable, or the existing local default."""
    value = os.environ.get(name)
    path = Path(value).expanduser() if value else Path(fallback)
    return path if path.is_absolute() else PROJECT_ROOT / path


def configure_cache(cache_dir: Path) -> Path:
    """Create a writable cache directory and point common ML caches at it."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KERAS_HOME", str(cache_dir / "keras"))
    os.environ.setdefault("TFHUB_CACHE_DIR", str(cache_dir / "tfhub"))
    return cache_dir
