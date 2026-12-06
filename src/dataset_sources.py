"""Resolve local, Kaggle, and public GitHub datasets into one directory."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

LOGGER = logging.getLogger(__name__)


def resolve_dataset(source: str = "local", *, dataset_path: str | Path | None = None,
                    dataset_id: str | None = None, dataset_url: str | None = None,
                    cache_dir: str | Path = "outputs/cache/datasets") -> Path:
    """Return a dataset directory usable by ``load_dataset_from_directory``."""
    source = source.lower()
    cache = Path(cache_dir).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    if source == "local":
        if not dataset_path:
            raise ValueError("local source requires --data/--dataset-path")
        root = Path(dataset_path).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {root}")
        return root
    if source == "kaggle":
        if not dataset_id:
            raise ValueError("kaggle source requires --dataset-id owner/dataset")
        try:
            import kagglehub  # optional dependency
        except ImportError as exc:
            raise RuntimeError("Kaggle source requires optional package 'kagglehub'. Install it in the cloud environment.") from exc
        try:
            downloaded = kagglehub.dataset_download(dataset_id, output_dir=str(cache / "kaggle"))
        except Exception as exc:
            raise RuntimeError("Kaggle download failed. Check dataset ID and Kaggle authentication.") from exc
        return _select_dataset_root(Path(downloaded))
    if source == "github":
        if not dataset_url:
            raise ValueError("github source requires --dataset-url")
        return _download_github(dataset_url, cache / "github")
    raise ValueError(f"Unsupported dataset source: {source}. Choose local, kaggle, or github.")


def _download_github(url: str, cache_dir: Path) -> Path:
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        raise ValueError("GitHub source must use a github.com URL")
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise ValueError("GitHub URL must include owner and repository")
    owner, repo = parts[0], parts[1].removesuffix(".git")
    branch = "main"
    if len(parts) >= 4 and parts[2] in {"tree", "archive"}:
        branch = parts[3].removesuffix(".zip")
    archive_url = url if parsed.path.endswith(".zip") else f"https://github.com/{owner}/{repo}/archive/refs/heads/{urllib.parse.quote(branch)}.zip"
    key = hashlib.sha256(archive_url.encode()).hexdigest()[:16]
    target = cache_dir / f"{owner}-{repo}-{key}"
    marker = target / ".source.json"
    if marker.is_file() and target.is_dir():
        return _select_dataset_root(target)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tunsl-github-", dir=cache_dir) as temp:
        archive = Path(temp) / "dataset.zip"
        try:
            urllib.request.urlretrieve(archive_url, archive)
        except Exception as exc:
            raise RuntimeError(f"GitHub dataset download failed: {archive_url}. Check URL, branch, rate limits, or Git LFS usage.") from exc
        extract = Path(temp) / "extract"
        _safe_extract(archive, extract)
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(extract, target)
    marker.write_text(json.dumps({"url": archive_url}, indent=2), encoding="utf-8")
    return _select_dataset_root(target)


def _safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        base = destination.resolve()
        for member in zipped.infolist():
            candidate = (destination / member.filename).resolve()
            if candidate != base and base not in candidate.parents:
                raise RuntimeError(f"Unsafe path in dataset archive: {member.filename}")
        zipped.extractall(destination)


def _select_dataset_root(root: Path) -> Path:
    """Prefer a nested Data directory, otherwise return the downloaded root."""
    candidates = [root / "Data", root / "dataset" / "Data", root / "dataset"]
    candidates += [p for p in root.rglob("Data") if p.is_dir()]
    candidates.append(root)
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.rglob("*.jpg")):
            return candidate
    return root
