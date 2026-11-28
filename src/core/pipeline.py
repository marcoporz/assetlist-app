"""Main processing pipeline orchestrating all steps."""
from __future__ import annotations

import logging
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

    def _export_markdown(self, project: AssetListProject, path: Path) -> None:
        lines = [
            f"# Asset List: {project.project}",
            f"**Source:** `{project.source}`  ",
            f"**Duration:** {project.source_duration:.1f}s  ",
            f"**Language:** {project.language}  ",
            f"**Created:** {project.created_at}  ",
            f"**LLM Engine:** {project.config.llm_engine.value if hasattr(project.config.llm_engine, 'value') else project.config.llm_engine}  ",
            "",
            "## Summary",
            f"- **Total assets:** {project.summary.get('total_assets', 0)}",
            f"- ✅ **Have:** {project.summary.get('have', 0)}",
            f"- 🔴 **Need:** {project.summary.get('need', 0)}",
            f"- ❓ **Missing description:** {project.summary.get('missing_descriptions', 0)}",
            f"- ⭐ **Optional:** {project.summary.get('optional', 0)}",
            "",
            "## By Type",
        ]
        for t, c in project.summary.get("by_type", {}).items():
            lines.append(f"- {t}: {c}")
        lines.append("")
        lines.append("## By Priority")
        for p, c in project.summary.get("by_priority", {}).items():
            lines.append(f"- {p}: {c}")
        lines.append("")

        # Assets table
        lines.append("## Assets")
        lines.append("")
        lines.append("| ✅ | ID | Type | Role | Priority | Status | Description | Rationale | Keywords | Duration | Sources | Notes |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")

        for asset in project.assets:
            checkbox = "☑️" if asset.status == AssetStatus.HAVE else "☐"
            status_icon = {
                AssetStatus.HAVE: "✅",
                AssetStatus.NEED: "🔴",
                AssetStatus.MISSING_DESC: "❓",
                AssetStatus.OPTIONAL: "⭐",
            }.get(asset.status, "❓")

            lines.append(
                f"| {checkbox} | {asset.id} | {asset.type.value} | {asset.role.value} | "
                f"{asset.priority.value} | {status_icon} | {asset.description[:80]} | {asset.rationale[:80]} | "
                f"{', '.join(asset.keywords[:3])} | {asset.duration_est:.1f}s | "
                f"{', '.join(asset.suggested_sources[:2])} | {asset.notes[:40]} |"
            )

        path.write_text("\n".join(lines), encoding="utf-8")

    def _export_csv(self, project: AssetListProject, path: Path) -> None:
        import csv

        fieldnames = [
            "project", "segment_id", "segment_start", "segment_end", "segment_text",
            "asset_id", "type", "role", "description", "rationale", "keywords",
            "duration_est", "priority", "status", "suggested_sources", "notes", "local_path"
        ]

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for segment in project.segments:
                for asset in segment.assets:
                    writer.writerow({
                        "project": project.project,
                        "segment_id": segment.id,
                        "segment_start": f"{segment.start:.2f}",
                        "segment_end": f"{segment.end:.2f}",
                        "segment_text": segment.text[:200],
                        "asset_id": asset.id,
                        "type": asset.type.value,
                        "role": asset.role.value,
                        "description": asset.description,
                        "rationale": asset.rationale,
                        "keywords": "; ".join(asset.keywords),
                        "duration_est": f"{asset.duration_est:.2f}",
                        "priority": asset.priority.value,
                        "status": asset.status.value,
                        "suggested_sources": "; ".join(asset.suggested_sources),
                        "notes": asset.notes,
                        "local_path": asset.path or "",
                    })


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