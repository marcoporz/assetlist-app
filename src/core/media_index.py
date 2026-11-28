"""Media index management for asset synchronization."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from .models import Asset, AssetStatus

if TYPE_CHECKING:
    from .models import AssetListProject

logger = logging.getLogger(__name__)


class MediaIndex:
    """Manages media/index.json for tracking available assets."""

    def __init__(self, index_path: Path):
        self.index_path = index_path
        self._index: dict = {}
        self._load()

    def _load(self) -> None:
        if self.index_path.exists():
            try:
                with open(self.index_path, "r", encoding="utf-8") as f:
                    self._index = json.load(f)
                logger.info(f"Loaded media index: {len(self._index.get('files', []))} files")
            except Exception as e:
                logger.warning(f"Failed to load media index: {e}")
                self._index = {"files": []}
        else:
            self._index = {"files": []}

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(self._index, f, indent=2, ensure_ascii=False)
        logger.debug(f"Saved media index to {self.index_path}")

    def scan_directory(self, media_dir: Path, extensions: set[str] | None = None) -> None:
        """Scan media directory and update index."""
        if extensions is None:
            extensions = {".mp4", ".mov", ".mkv", ".webm", ".avi",  # video
                          ".jpg", ".jpeg", ".png", ".webp", ".gif", ".svg", ".tiff",  # images
                          ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus",  # audio
                          ".srt", ".vtt", ".ass"}  # subtitles

        files = []
        for ext in extensions:
            for path in media_dir.rglob(f"*{ext}"):
                rel_path = path.relative_to(media_dir)
                stat = path.stat()
                files.append({
                    "path": str(rel_path),
                    "absolute_path": str(path),
                    "size": stat.st_size,
                    "modified": stat.st_mtime,
                    "extension": path.suffix.lower(),
                })

        self._index = {"files": files}
        self.save()
        logger.info(f"Scanned {len(files)} media files in {media_dir}")

    def find_asset(self, asset: Asset) -> tuple[AssetStatus, str | None]:
        """Check if asset exists in index. Returns (status, path)."""
        if not asset.keywords and not asset.description:
            return AssetStatus.MISSING_DESC, None

        # Search by keywords in filename/path
        search_terms = asset.keywords + [asset.description]
        search_terms = [t.lower() for t in search_terms if t]

        for file_info in self._index.get("files", []):
            file_path = file_info["path"].lower()
            file_name = Path(file_path).stem.lower()

            for term in search_terms:
                if term.lower() in file_path or term.lower() in file_name:
                    return AssetStatus.HAVE, file_info["absolute_path"]

        # Check suggested sources for local paths
        for source in asset.suggested_sources:
            if source in ("self-record", "screen-record", "archive"):
                # These imply user has it locally but not indexed
                pass

        return AssetStatus.NEED, None

    def sync_project_assets(self, project: "AssetListProject") -> dict:
        """Sync all project assets against index. Returns sync stats."""
        stats = {"checked": 0, "have": 0, "need": 0, "missing_desc": 0, "updated": 0}

        for asset in project.all_assets():
            stats["checked"] += 1
            status, path = self.find_asset(asset)

            if status == AssetStatus.HAVE and path:
                asset.status = AssetStatus.HAVE
                asset.path = path
                stats["have"] += 1
                stats["updated"] += 1
            elif status == AssetStatus.MISSING_DESC:
                asset.status = AssetStatus.MISSING_DESC
                stats["missing_desc"] += 1
            else:
                asset.status = AssetStatus.NEED
                stats["need"] += 1

        project.recompute_summary()
        return stats


def create_default_index(media_dir: Path) -> MediaIndex:
    """Create a default media index for a project."""
    index_path = media_dir / "index.json"
    index = MediaIndex(index_path)
    if not index_path.exists():
        index.scan_directory(media_dir)
    return index