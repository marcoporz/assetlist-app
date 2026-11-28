"""Main processing pipeline orchestrating all steps."""
from __future__ import annotations

import logging
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from .analyzer import LLMAnalyzer
from .media_index import MediaIndex, create_default_index
from .models import (
    AnalysisConfig,
    AssetListProject,
    AssetStatus,
    LLMEngine,
    WhisperModel,
)
from .transcriber import Transcriber

if TYPE_CHECKING:
    from .models import Segment

logger = logging.getLogger(__name__)


ProgressCallback = Callable[[str, float], None]  # (message, progress 0-1)


class AssetListPipeline:
    """Orchestrates the full asset list generation pipeline."""

    def __init__(self, config: AnalysisConfig, progress_callback: ProgressCallback | None = None):
        self.config = config
        self.progress = progress_callback or (lambda msg, pct: None)
        self.transcriber = Transcriber(config)
        self.analyzer = LLMAnalyzer(config)
        self.media_index: MediaIndex | None = None
        self._temp_dir: Path | None = None

    def _update_progress(self, message: str, progress: float) -> None:
        self.progress(message, progress)
        logger.info(f"[{progress*100:.0f}%] {message}")

    def run(self) -> AssetListProject:
        """Execute the full pipeline."""
        self._update_progress("Initializing...", 0.0)

        # Setup project
        project_name = self.config.project_name or Path(self.config.source_path).stem
        output_dir = self.config.output_dir / project_name
        output_dir.mkdir(parents=True, exist_ok=True)

        # Setup media index
        if self.config.media_index_path:
            self.media_index = MediaIndex(self.config.media_index_path)
        elif self.config.auto_sync:
            media_dir = output_dir.parent / "media"
            self.media_index = create_default_index(media_dir)

        # Create temp directory for audio extraction
        self._temp_dir = Path(tempfile.mkdtemp(prefix=f"assetlist_{project_name}_"))
        logger.debug(f"Temp directory: {self._temp_dir}")

        try:
            # Step 1: Extract audio & get duration
            self._update_progress("Extracting audio...", 0.05)
            audio_path = self._temp_dir / "audio.wav"
            self.transcriber.extract_audio(self.config.source_path, audio_path)
            duration = self.transcriber.get_duration(self.config.source_path)

            # Step 2: Transcribe
            self._update_progress("Transcribing with Whisper...", 0.15)
            transcription = self.transcriber.transcribe(audio_path)

            # Step 3: Split into semantic units
            self._update_progress("Segmenting transcript...", 0.35)
            segments = self.transcriber.split_into_semantic_units(transcription)

            # Step 4: Analyze context & plan assets
            self._update_progress("Analyzing content & planning assets...", 0.5)
            segments = self.analyzer.analyze_all_segments(segments)

            # Step 5: Build project
            self._update_progress("Building project...", 0.8)
            project = AssetListProject(
                project=project_name,
                source=str(self.config.source_path),
                source_duration=duration,
                language=transcription.language,
                created_at=datetime.now().isoformat(),
                config=self.config,
                # Don't pass segments here; use add_segment to properly populate flat assets list
            )
            # Populate flat assets list from segments
            for segment in segments:
                project.add_segment(segment)
            # Global assets: music bed, etc.
            for asset in self.analyzer.plan_global_assets(duration):
                project.add_global_asset(asset)
            project.recompute_summary()

            # Step 6: Sync with media index
            if self.media_index:
                self._update_progress("Syncing with media library...", 0.9)
                self.media_index.sync_project_assets(project)

            # Step 7: Export outputs
            self._update_progress("Exporting results...", 0.95)
            self._export_project(project, output_dir)

            self._update_progress("Complete!", 1.0)
            return project

        finally:
            # Cleanup temp directory
            if self._temp_dir and self._temp_dir.exists():
                shutil.rmtree(self._temp_dir, ignore_errors=True)

    def _export_project(self, project: AssetListProject, output_dir: Path) -> None:
        """Export project to JSON, Markdown, CSV."""
        output_dir.mkdir(parents=True, exist_ok=True)

        # JSON (full data)
        if self.config.generate_json:
            json_path = output_dir / "assetlist.json"
            with open(json_path, "w", encoding="utf-8") as f:
                f.write(project.model_dump_json(indent=2, exclude={"config": {"source_path"}}))
            logger.info(f"Exported JSON: {json_path}")

        # Markdown (human readable)
        if self.config.generate_markdown:
            md_path = output_dir / "assetlist.md"
            self._export_markdown(project, md_path)
            logger.info(f"Exported Markdown: {md_path}")

        # CSV (for bulk downloaders)
        if self.config.generate_csv:
            csv_path = output_dir / "assetlist.csv"
            self._export_csv(project, csv_path)
            logger.info(f"Exported CSV: {csv_path}")

    @staticmethod
    def _value(value) -> str:
        return value.value if hasattr(value, "value") else str(value)

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        seconds = max(0.0, float(seconds))
        minutes = int(seconds // 60)
        rest = seconds - minutes * 60
        return f"{minutes:02d}:{rest:04.1f}"

    @staticmethod
    def _clean_cell(text: str, limit: int = 0) -> str:
        text = re.sub(r"\s+", " ", text or "").strip()
        text = text.replace("|", "\\|")
        if limit and len(text) > limit:
            text = text[: limit - 1].rstrip(" ,;:") + "…"
        return text

    def _status_icon(self, asset) -> str:
        status = self._value(asset.status)
        return {
            AssetStatus.HAVE.value: "✅",
            AssetStatus.NEED.value: "🔴",
            AssetStatus.MISSING_DESC.value: "❓",
            AssetStatus.OPTIONAL.value: "⭐",
        }.get(status, "❓")

    VISUAL_TYPES = {"clip", "image", "logo", "screenshot", "text", "ui", "png"}

    # Friendly type labels
    TYPE_LABEL = {
        "clip": "🎬 Video clip",
        "image": "🖼️ Immagine/Photo",
        "logo": "🏷️ Logo",
        "screenshot": "📸 Screenshot",
        "text": "📝 Testo/Card",
        "ui": "🎨 Grafica/UI",
        "png": "🖼️ PNG trasparente",
    }

    def _export_markdown(self, project: AssetListProject, path: Path) -> None:
        lines = [
            f"# 🛒 Shopping List — {project.project}",
            f"",
            f"**Video:** `{project.source}`  ",
            f"**Durata:** {self._fmt_time(project.source_duration)}  ",
            f"**Lingua:** {project.language}  ",
            f"**Generato:** {project.created_at[:19].replace('T', ' ')}  ",
            f"",
            "---",
            f"",
        ]

        # Collect visual assets in order
        visual_assets = []
        for segment in project.segments:
            for asset in segment.assets:
                if self._value(asset.type) in self.VISUAL_TYPES:
                    visual_assets.append((segment, asset))

        # Simple numbered list - one line per asset
        for idx, (segment, asset) in enumerate(visual_assets, 1):
            checkbox = "✅" if self._value(asset.status) == AssetStatus.HAVE.value else "☐"
            tipo = self.TYPE_LABEL.get(self._value(asset.type), self._value(asset.type))
            when = self._fmt_time(asset.start)
            desc = self._clean_cell(asset.description.lstrip("?¿"), 140)
            why = self._clean_cell(asset.rationale, 160)
            sources = ", ".join(asset.suggested_sources[:3]) if asset.suggested_sources else "—"

            lines.append(f"## {idx}. {checkbox} **{when}** — {tipo}")
            lines.append(f"")
            lines.append(f"**Cosa cercare:** {desc}")
            lines.append(f"")
            lines.append(f"**Perché serve qui:** {why}")
            lines.append(f"")
            lines.append(f"**Parole chiave:** {', '.join(asset.keywords[:5]) if asset.keywords else '—'}")
            lines.append(f"")
            lines.append(f"**Dove trovarlo:** {sources}")
            lines.append(f"")
            lines.append(f"---")
            lines.append(f"")

        # Summary at the end
        total = len(visual_assets)
        have = sum(1 for _, a in visual_assets if self._value(a.status) == AssetStatus.HAVE.value)
        need = total - have

        lines.append(f"## 📊 Riassunto")
        lines.append(f"")
        lines.append(f"- **Totale asset visivi:** {total}")
        lines.append(f"- ✅ **Hai già:** {have}")
        lines.append(f"- 🔴 **Da cercare:** {need}")
        lines.append(f"")
        lines.append(f"### Per tipo:")
        type_counts: dict[str, int] = {}
        for _, asset in visual_assets:
            t = self._value(asset.type)
            if t in self.VISUAL_TYPES:
                type_counts[t] = type_counts.get(t, 0) + 1
        for t, c in sorted(type_counts.items()):
            label = self.TYPE_LABEL.get(t, t)
            lines.append(f"- {label}: {c}")

        path.write_text("\n".join(lines), encoding="utf-8")

    def _export_csv(self, project: AssetListProject, path: Path) -> None:
        import csv

        fieldnames = [
            "project", "segment_id", "segment_start", "segment_end", "segment_text",
            "asset_id", "type", "role", "layer", "start", "duration_est", "intent",
            "description", "rationale", "keywords", "priority", "status",
            "animation", "transition_in", "text_overlay", "suggested_sources",
            "notes", "local_path",
        ]

        def row_for(asset, segment=None) -> dict:
            return {
                "project": project.project,
                "segment_id": segment.id if segment else "",
                "segment_start": f"{segment.start:.2f}" if segment else "",
                "segment_end": f"{segment.end:.2f}" if segment else "",
                "segment_text": segment.text[:200] if segment else "",
                "asset_id": asset.id,
                "type": self._value(asset.type),
                "role": self._value(asset.role),
                "layer": asset.layer,
                "start": f"{asset.start:.2f}",
                "duration_est": f"{asset.duration_est:.2f}",
                "intent": asset.intent,
                "description": asset.description,
                "rationale": asset.rationale,
                "keywords": "; ".join(asset.keywords),
                "priority": self._value(asset.priority),
                "status": self._value(asset.status),
                "animation": asset.animation,
                "transition_in": asset.transition_in,
                "text_overlay": asset.text_overlay or "",
                "suggested_sources": "; ".join(asset.suggested_sources),
                "notes": asset.notes,
                "local_path": asset.path or "",
            }

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for segment in project.segments:
                for asset in segment.assets:
                    writer.writerow(row_for(asset, segment))
            for asset in project.global_assets:
                writer.writerow(row_for(asset))


def create_pipeline(
    source_path: Path,
    output_dir: Path | None = None,
    project_name: str | None = None,
    whisper_model: WhisperModel = WhisperModel.SMALL,
    language: str | None = None,
    llm_engine: LLMEngine = LLMEngine.OLLAMA,
    ollama_model: str = "llama3.1:8b",
    ollama_host: str = "http://localhost:11434",
    openai_api_key: str | None = None,
    anthropic_api_key: str | None = None,
    media_index_path: Path | None = None,
    auto_sync: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> AssetListPipeline:
    """Factory function to create a configured pipeline."""
    config = AnalysisConfig(
        source_path=source_path,
        project_name=project_name,
        output_dir=output_dir or Path("projects"),
        whisper_model=whisper_model,
        language=language,
        llm_engine=llm_engine,
        ollama_model=ollama_model,
        ollama_host=ollama_host,
        openai_api_key=openai_api_key,
        anthropic_api_key=anthropic_api_key,
        media_index_path=media_index_path,
        auto_sync=auto_sync,
    )
    return AssetListPipeline(config, progress_callback)