"""Core data models for AssetList application."""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class AssetType(str, Enum):
    """Type of asset needed."""
    CLIP = "clip"           # Video clip (b-roll, demonstration, etc.)
    IMAGE = "image"         # Static image (photo, diagram, screenshot)
    LOGO = "logo"           # Logo/brand asset (usually vector or transparent PNG)
    PNG = "png"             # Generic PNG with transparency (overlay, icon, UI element)
    SFX = "sfx"             # Sound effect
    MUSIC = "music"         # Background music track
    FOOTAGE = "footage"     # Raw footage (longer clips, talking head, etc.)


class AssetRole(str, Enum):
    """Role of asset in the timeline."""
    BROLL = "broll"         # B-roll over voiceover
    AROLL = "aroll"         # A-roll (talking head, main footage)
    OVERLAY = "overlay"     # Overlay on top of base layer (logo, text, UI)
    TRANSITION = "transition"  # Transition element
    BACKGROUND = "background"  # Full-screen background
    FACE = "face"           # Talking head / face camera


class AssetStatus(str, Enum):
    """Availability status of asset."""
    HAVE = "have"           # Already in media library
    NEED = "need"           # Need to acquire/create
    MISSING_DESC = "missing_desc"  # Description exists but no source identified
    OPTIONAL = "optional"   # Nice to have


class Priority(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class LLMEngine(str, Enum):
    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    NONE = "none"  # Skip LLM analysis, use heuristics only


class WhisperModel(str, Enum):
    TINY = "tiny"
    BASE = "base"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE_V2 = "large-v2"
    LARGE_V3 = "large-v3"
    DISTIL_SMALL = "distil-small.en"
    DISTIL_MEDIUM = "distil-medium.en"
    DISTIL_LARGE_V2 = "distil-large-v2"
    DISTIL_LARGE_V3 = "distil-large-v3"


class Segment(BaseModel):
    """A semantic segment of the transcript (sentence or thought unit)."""
    id: str
    start: float
    end: float
    text: str
    topic: str = ""
    intent: str = ""          # What the speaker is trying to achieve
    mood: str = ""            # energetic, calm, serious, excited, etc.
    visual_cues: list[str] = Field(default_factory=list)  # Suggested visuals from LLM
    assets: list["Asset"] = Field(default_factory=list)


class Asset(BaseModel):
    """A single asset needed for a segment."""
    id: str
    type: AssetType
    role: AssetRole
    description: str
    rationale: str = ""  # WHY this asset is needed at this specific timestamp
    keywords: list[str] = Field(default_factory=list)  # Search keywords for stock sites
    duration_est: float = 0.0  # Estimated duration in seconds
    priority: Priority = Priority.MEDIUM
    status: AssetStatus = AssetStatus.NEED
    suggested_sources: list[str] = Field(default_factory=list)  # pexels, pixabay, screen-record, etc.
    notes: str = ""
    path: str | None = None  # Local path if HAVE
    segment_id: str = ""  # Back-reference to segment


class TranscriptionResult(BaseModel):
    """Result of transcription step."""
    language: str
    duration: float
    segments: list[dict]  # Raw Whisper segments with word timestamps
    text: str


class AnalysisConfig(BaseModel):
    """Configuration for analysis pipeline."""
    model_config = ConfigDict(use_enum_values=True)

    # Input
    source_path: Path
    language: str | None = None  # None = auto-detect for transcription
    whisper_model: WhisperModel = WhisperModel.SMALL
    device: str = "auto"  # auto, cpu, cuda
    compute_type: str = "auto"  # auto, int8, float16, float32

    # LLM Analysis
    llm_engine: LLMEngine = LLMEngine.OLLAMA
    ollama_model: str = "llama3.1:8b"
    ollama_host: str = "http://localhost:11434"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-3-haiku-20240307"

    # Output
    project_name: str | None = None
    output_dir: Path = Path("projects")
    generate_markdown: bool = True
    generate_csv: bool = True
    generate_json: bool = True

    # Media index sync
    media_index_path: Path | None = None
    auto_sync: bool = True

    # UI Language
    ui_language: str = "en"  # "en" or "it"


class AssetListProject(BaseModel):
    """Complete asset list project."""
    project: str
    source: str
    source_duration: float
    language: str
    created_at: str
    config: AnalysisConfig
    segments: list[Segment] = Field(default_factory=list)
    assets: list[Asset] = Field(default_factory=list)
    summary: dict = Field(default_factory=dict)

    def add_segment(self, segment: Segment) -> None:
        self.segments.append(segment)
        for asset in segment.assets:
            asset.segment_id = segment.id
            self.assets.append(asset)

    def recompute_summary(self) -> None:
        total = len(self.assets)
        have = sum(1 for a in self.assets if a.status == AssetStatus.HAVE)
        need = sum(1 for a in self.assets if a.status == AssetStatus.NEED)
        missing_desc = sum(1 for a in self.assets if a.status == AssetStatus.MISSING_DESC)
        optional = sum(1 for a in self.assets if a.status == AssetStatus.OPTIONAL)
        self.summary = {
            "total_assets": total,
            "have": have,
            "need": need,
            "missing_descriptions": missing_desc,
            "optional": optional,
            "by_type": {},
            "by_priority": {},
        }
        for asset in self.assets:
            self.summary["by_type"][asset.type.value] = self.summary["by_type"].get(asset.type.value, 0) + 1
            self.summary["by_priority"][asset.priority.value] = self.summary["by_priority"].get(asset.priority.value, 0) + 1


# Forward reference resolution
Segment.model_rebuild()