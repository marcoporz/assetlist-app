"""Core data models for AssetList application."""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class AssetType(str, Enum):
    """Type of asset needed (mirrors the shotlist 'kind' vocabulary)."""
    CLIP = "clip"             # Moving video / b-roll
    IMAGE = "image"           # Static image (photo, illustration, diagram)
    LOGO = "logo"             # Logo/brand asset (usually vector or transparent PNG)
    SCREENSHOT = "screenshot" # Website, app, document, news headline, archive
    TEXT = "text"             # Title card / text overlay
    UI = "ui"                 # Graphic element, stat card, HUD, versus graphic
    PNG = "png"               # Generic PNG with transparency (overlay, icon)
    SFX = "sfx"               # Sound effect
    MUSIC = "music"           # Background music track
    FOOTAGE = "footage"       # Raw footage (longer clips, talking head, etc.)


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
    """A semantic beat of the transcript (one shot-sized unit)."""
    id: str
    start: float
    end: float
    text: str
    topic: str = ""
    intent: str = ""          # What the visual must communicate
    mood: str = ""            # energetic, calm, serious, excited, etc.
    section: str = ""         # hook | context | evidence | turn | conclusion
    visual_cues: list[str] = Field(default_factory=list)  # Suggested visuals
    assets: list["Asset"] = Field(default_factory=list)


class Asset(BaseModel):
    """A single asset needed for a beat."""
    id: str
    type: AssetType
    role: AssetRole
    description: str          # Primary suggestion, "?description" when not available
    rationale: str = ""       # WHY this asset is needed at this specific timestamp
    intent: str = ""          # What the shot must communicate (shotlist-style intent)
    layer: str = "base"       # base | overlay
    start: float = 0.0        # Start time in clean voiceover time
    keywords: list[str] = Field(default_factory=list)  # Search keywords for stock sites
    duration_est: float = 0.0  # Estimated duration in seconds
    priority: Priority = Priority.MEDIUM
    status: AssetStatus = AssetStatus.NEED
    suggested_sources: list[str] = Field(default_factory=list)  # pexels, pixabay, screen-record, etc.
    animation: str = "static"  # static | push-in-slow | ... (shotlist vocabulary)
    transition_in: str = "cut" # cut | glitch | flash | dip-to-black | whip-pan
    text_overlay: str | None = None  # Exact text for kind=text / ui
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
    global_assets: list[Asset] = Field(default_factory=list)  # music bed, global SFX
    summary: dict = Field(default_factory=dict)

    def add_segment(self, segment: Segment) -> None:
        self.segments.append(segment)
        for asset in segment.assets:
            asset.segment_id = segment.id
            self.assets.append(asset)

    def add_global_asset(self, asset: Asset) -> None:
        """Add an asset that is not tied to a single beat (e.g. music bed)."""
        asset.segment_id = ""
        self.global_assets.append(asset)

    def all_assets(self) -> list[Asset]:
        """Every asset, including global ones, in playback order."""
        combined = list(self.assets) + list(self.global_assets)
        combined.sort(key=lambda asset: (asset.start, 0 if asset.layer == "base" else 1))
        return combined

    def recompute_summary(self) -> None:
        def _value(v):
            return v.value if hasattr(v, "value") else str(v)

        assets = self.all_assets()
        total = len(assets)
        have = sum(1 for a in assets if _value(a.status) == AssetStatus.HAVE.value)
        need = sum(1 for a in assets if _value(a.status) == AssetStatus.NEED.value)
        missing_desc = sum(1 for a in assets if _value(a.status) == AssetStatus.MISSING_DESC.value)
        optional = sum(1 for a in assets if _value(a.status) == AssetStatus.OPTIONAL.value)
        self.summary = {
            "total_assets": total,
            "have": have,
            "need": need,
            "missing_descriptions": missing_desc,
            "optional": optional,
            "by_type": {},
            "by_priority": {},
        }
        for asset in assets:
            t = _value(asset.type)
            p = _value(asset.priority)
            self.summary["by_type"][t] = self.summary["by_type"].get(t, 0) + 1
            self.summary["by_priority"][p] = self.summary["by_priority"].get(p, 0) + 1


# Forward reference resolution
Segment.model_rebuild()