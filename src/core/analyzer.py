"""Content analysis and shotlist-style asset planning.

Two planners cooperate here:

* :class:`HeuristicPlanner` always runs first. It guarantees a complete,
  gap-free list even when no LLM is installed.
* The LLM, when available, re-plans beats in small batches with a shotlist
  prompt. Its slots replace the heuristic base shot, while heuristic overlays
  and SFX are kept as a safety net.
"""
from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING

import ollama
import requests

from .heuristics import HeuristicPlanner
from .models import (
    AnalysisConfig,
    Asset,
    AssetRole,
    AssetStatus,
    AssetType,
    LLMEngine,
    Priority,
    Segment,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

BATCH_SIZE = 8

ALLOWED_TYPES = {t.value for t in AssetType}
ALLOWED_ANIMATIONS = {
    "static", "push-in-slow", "pull-out-slow", "push-in-fast",
    "pan-lr", "pan-rl", "drift-up",
}
ALLOWED_TRANSITIONS = {"cut", "glitch", "flash", "dip-to-black", "whip-pan", "cross-dissolve"}

KIND_ALIASES = {
    "b-roll": "clip",
    "broll": "clip",
    "video": "clip",
    "footage": "clip",
    "photo": "image",
    "picture": "image",
    "still": "image",
    "graphic": "ui",
    "title": "text",
    "title-card": "text",
    "text-card": "text",
    "screengrab": "screenshot",
    "screen": "screenshot",
    "document": "screenshot",
    "sound": "sfx",
    "sound-effect": "sfx",
    "bgm": "music",
    "track": "music",
}

BATCH_PROMPT = """You are a senior video editor planning the visual assets for a talking-head or voiceover video.

You receive consecutive transcript beats. For EACH beat plan:
1. exactly ONE base shot (layer "base") that covers the whole beat;
2. zero to two overlay assets (layer "overlay") ONLY when the beat contains a number, a date/year, a direct quote, or an explicit comparison.

Think like a shotlist: every shot must be concrete, filmable and specific to the words being spoken at that exact moment. Never write generic visuals such as "b-roll about the topic" or "corporate footage".

Return ONLY valid JSON:
{
  "slots": [
    {
      "beat": 12,
      "layer": "base",
      "kind": "clip",
      "intent": "What the shot must communicate, max 90 chars",
      "description": "?Precise visual: subject, action, framing, era",
      "why": "Why this exact shot is needed at this exact line",
      "keywords": ["3", "to", "6", "search", "terms"],
      "sources": ["pexels", "archive.org"],
      "animation": "static",
      "transition": "cut",
      "text": null,
      "priority": "high",
      "notes": "short production note"
    }
  ]
}

Rules:
- kind: clip | image | logo | screenshot | text | ui
- animation: static | push-in-slow | pull-out-slow | push-in-fast | pan-lr | pan-rl | drift-up
- transition: cut | glitch | flash | dip-to-black | whip-pan | cross-dissolve
- sources: pexels, pixabay, unsplash, wikimedia, archive.org, news archive, screen-record, self-record, brand press kit, self-create, canva, resolve, freesound
- description MUST start with "?" because the asset still has to be found or created.
- why MUST quote or paraphrase the beat text and explain the editorial reason.
- Use "cut" for almost every beat. Use another transition only at a clear section change.
- Overlays: set layer "overlay", keep duration short (1-3s), and put the exact words in "text".
- For numbers/dates, the base shot may be the document and the overlay the number, or vice versa.
- Brands: logos or product shots. People: archival portraits. Claims: documents, headlines, screenshots. Places: establishing shots.
- If the beat is filler, a reaction or a transition sentence, use a reaction shot or an archive montage.
- Never repeat the same description as the previous beat; change angle, subject or scale.
- One base slot per beat, always. Overlays are optional."""


class LLMAnalyzer:
    """Plans shotlist-style assets for every transcript beat."""

    def __init__(self, config: AnalysisConfig):
        self.config = config
        self._client = None
        self._ollama_ok: bool | None = None
        self._llm_failed = False
        self.planner: HeuristicPlanner | None = None

    # -- LLM plumbing -------------------------------------------------------

    def _get_ollama_client(self):
        if self._client is None:
            self._client = ollama.Client(host=self.config.ollama_host)
        return self._client

    def _call_ollama(self, model: str, system: str, user: str) -> str:
        try:
            client = self._get_ollama_client()
            response = client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                options={"temperature": 0.25, "num_predict": 2048},
            )
            return response["message"]["content"]
        except Exception as e:
            logger.warning(f"Ollama call failed: {e}")
            raise

    def _call_openai(self, system: str, user: str) -> str:
        if not self.config.openai_api_key:
            raise ValueError("OpenAI API key not configured")
        headers = {
            "Authorization": f"Bearer {self.config.openai_api_key}",
            "Content-Type": "application/json",
        }
        data = {
            "model": self.config.openai_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.25,
            "max_tokens": 2048,
        }
        resp = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=data, timeout=90)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def _call_anthropic(self, system: str, user: str) -> str:
        if not self.config.anthropic_api_key:
            raise ValueError("Anthropic API key not configured")
        headers = {
            "x-api-key": self.config.anthropic_api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        data = {
            "model": self.config.anthropic_model,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "temperature": 0.25,
            "max_tokens": 2048,
        }
        resp = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=data, timeout=90)
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]

    def _check_ollama_available(self) -> bool:
        try:
            resp = requests.get(f"{self.config.ollama_host}/api/tags", timeout=2)
            return resp.status_code == 200
        except Exception:
            return False

    def _engine(self) -> str:
        engine = self.config.llm_engine
        return engine.value if hasattr(engine, "value") else str(engine)

    def _llm_available(self) -> bool:
        engine = self._engine()
        if engine == LLMEngine.NONE.value or engine == "none":
            return False
        if engine == LLMEngine.OLLAMA.value:
            if self._ollama_ok is None:
                self._ollama_ok = self._check_ollama_available()
                if not self._ollama_ok:
                    logger.warning("Ollama not available, using heuristic planner only")
            return self._ollama_ok
        if engine == LLMEngine.OPENAI.value:
            return bool(self.config.openai_api_key)
        if engine == LLMEngine.ANTHROPIC.value:
            return bool(self.config.anthropic_api_key)
        return False

    def _call_llm(self, system: str, user: str) -> str:
        engine = self._engine()
        if engine == LLMEngine.OLLAMA.value:
            return self._call_ollama(self.config.ollama_model, system, user)
        if engine == LLMEngine.OPENAI.value:
            return self._call_openai(system, user)
        if engine == LLMEngine.ANTHROPIC.value:
            return self._call_anthropic(system, user)
        raise ValueError(f"Unknown LLM engine: {engine}")

    @staticmethod
    def _parse_json_response(response: str) -> dict | list:
        """Extract the first JSON object/array from an LLM response."""
        fenced = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", response, re.DOTALL)
        if fenced:
            return json.loads(fenced.group(1))

        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder()
        for match in re.finditer(r"[\[{]", response):
            try:
                value, _ = decoder.raw_decode(response[match.start():])
                return value
            except json.JSONDecodeError:
                continue
        raise ValueError("No JSON found in LLM response")

    # -- normalization ------------------------------------------------------

    @staticmethod
    def _as_list(value) -> list[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str) and value.strip():
            return [part.strip() for part in re.split(r"[,;]", value) if part.strip()]
        return []

    @staticmethod
    def _normalize_kind(value) -> str:
        kind = str(value or "clip").strip().lower()
        kind = KIND_ALIASES.get(kind, kind)
        return kind if kind in ALLOWED_TYPES else "clip"

    @staticmethod
    def _normalize_priority(value) -> str:
        priority = str(value or "medium").strip().lower()
        return priority if priority in {"high", "medium", "low"} else "medium"

    @staticmethod
    def _normalize_animation(value) -> str:
        animation = str(value or "static").strip().lower()
        return animation if animation in ALLOWED_ANIMATIONS else "static"

    @staticmethod
    def _normalize_transition(value) -> str:
        transition = str(value or "cut").strip().lower()
        return transition if transition in ALLOWED_TRANSITIONS else "cut"

    @staticmethod
    def _ensure_placeholder(description: str) -> str:
        description = re.sub(r"\s+", " ", description or "").strip()
        if not description:
            return "?Visual for this beat"
        if description.startswith(("?", "¿")):
            return description
        return "?" + description

    # -- batch planning -----------------------------------------------------

    def _batch_prompt(self, segments: list[Segment], batch: list[Segment], offset: int) -> str:
        lines = [f"Total beats in the video: {len(segments)}."]
        if offset > 0:
            lines.append(f'Previous beat: "{segments[offset - 1].text}"')
        if offset + len(batch) < len(segments):
            lines.append(f'Next beat: "{segments[offset + len(batch)].text}"')
        lines.append("")
        lines.append("BEATS:")
        for position, segment in enumerate(batch):
            absolute = offset + position
            lines.append(
                f'[{absolute}] {segment.start:.1f}-{segment.end:.1f}s '
                f'({segment.end - segment.start:.1f}s) "{segment.text}"'
            )
        lines.append("")
        lines.append("Plan every beat above. Return the JSON object with the slots array.")
        return "\n".join(lines)

    def _plan_batch(self, segments: list[Segment], batch: list[Segment], offset: int) -> list[dict]:
        try:
            response = self._call_llm(BATCH_PROMPT, self._batch_prompt(segments, batch, offset))
            payload = self._parse_json_response(response)
            if isinstance(payload, dict):
                slots = payload.get("slots", [])
            elif isinstance(payload, list):
                slots = payload
            else:
                slots = []
            if not isinstance(slots, list):
                raise ValueError("LLM 'slots' is not a list")
            logger.info(f"LLM planned {len(slots)} slots for beats {offset}-{offset + len(batch) - 1}")
            return [slot for slot in slots if isinstance(slot, dict)]
        except Exception as e:
            logger.warning(f"LLM batch planning failed (beats {offset}-{offset + len(batch) - 1}): {e}")
            self._llm_failed = True
            return []

    def _slot_to_asset(self, slot: dict, segment: Segment, index: int, suffix: str, layer: str) -> Asset:
        kind = self._normalize_kind(slot.get("kind") or slot.get("type"))
        description = self._ensure_placeholder(str(slot.get("description") or slot.get("suggest") or ""))
        why = str(slot.get("why") or slot.get("rationale") or "").strip()
        if not why:
            why = (
                f'The line "{segment.text[:90]}" needs a concrete visual at this exact moment '
                "so the viewer can follow the claim."
            )
        intent = str(slot.get("intent") or "").strip() or description.lstrip("?")
        text = slot.get("text") or slot.get("text_overlay")
        if isinstance(text, (dict, list)):
            text = None
        if text is not None:
            text = str(text).strip() or None
        keywords = self._as_list(slot.get("keywords"))
        if not keywords:
            keywords = [kind]
        sources = self._as_list(slot.get("sources") or slot.get("suggested_sources"))
        if not sources:
            sources = ["pexels", "pixabay"] if kind in {"clip", "image"} else ["self-create"]

        duration = segment.end - segment.start
        if layer == "overlay":
            raw_offset = slot.get("start_offset", 0.2)
            try:
                offset = float(raw_offset)
            except (TypeError, ValueError):
                offset = 0.2
            offset = min(max(offset, 0.0), max(duration - 0.3, 0.0))
            start = segment.start + offset
            overlay_duration = min(2.5, max(0.8, duration - offset))
        else:
            start = segment.start
            overlay_duration = duration

        role = AssetRole.OVERLAY if layer == "overlay" else AssetRole.BROLL
        if kind == "music":
            role = AssetRole.BACKGROUND
        elif kind == "sfx":
            role = AssetRole.TRANSITION

        return Asset(
            id=f"s{index + 1:02d}_{suffix}",
            type=AssetType(kind),
            role=role,
            description=description,
            rationale=why,
            intent=intent,
            layer=layer,
            start=round(start, 2),
            keywords=keywords,
            duration_est=round(overlay_duration, 2),
            priority=Priority(self._normalize_priority(slot.get("priority"))),
            status=AssetStatus.NEED,
            suggested_sources=sources,
            animation=self._normalize_animation(slot.get("animation")),
            transition_in=self._normalize_transition(slot.get("transition") or slot.get("transition_in")),
            text_overlay=text,
            notes=str(slot.get("notes") or "").strip(),
            segment_id=segment.id,
        )

    def _apply_slots(
        self,
        segments: list[Segment],
        batch: list[Segment],
        offset: int,
        slots: list[dict],
    ) -> None:
        grouped: dict[int, list[dict]] = {}
        for slot in slots:
            raw_beat = slot.get("beat", slot.get("index"))
            try:
                beat = int(raw_beat)
            except (TypeError, ValueError):
                continue
            if not (offset <= beat < offset + len(batch)):
                continue
            grouped.setdefault(beat, []).append(slot)

        for position, segment in enumerate(batch):
            absolute = offset + position
            beat_slots = grouped.get(absolute, [])
            if not beat_slots:
                continue

            heuristic = list(segment.assets)
            heuristic_base = next((a for a in heuristic if a.layer == "base"), None)
            heuristic_overlays = [a for a in heuristic if a.layer == "overlay" and a.type != AssetType.SFX]
            heuristic_sfx = [a for a in heuristic if a.type == AssetType.SFX]

            base_slot = next((s for s in beat_slots if str(s.get("layer", "base")).lower() != "overlay"), None)
            overlay_slots = [s for s in beat_slots if str(s.get("layer", "base")).lower() == "overlay"]

            assets: list[Asset] = []
            if base_slot is not None:
                base = self._slot_to_asset(base_slot, segment, absolute, "base", "base")
                assets.append(base)
                segment.intent = base.intent
                segment.visual_cues = [base.description]
            elif heuristic_base is not None:
                assets.append(heuristic_base)

            overlay_texts: set[str] = set()
            for overlay_index, slot in enumerate(overlay_slots[:2], start=1):
                overlay = self._slot_to_asset(slot, segment, absolute, f"o{overlay_index}", "overlay")
                if overlay.text_overlay:
                    overlay_texts.add(overlay.text_overlay.lower())
                assets.append(overlay)

            # Keep heuristic overlays that the LLM did not cover.
            overlay_count = len(overlay_slots)
            for fallback in heuristic_overlays:
                if overlay_count >= 2:
                    break
                if fallback.text_overlay and fallback.text_overlay.lower() in overlay_texts:
                    continue
                if any(
                    a.text_overlay and fallback.text_overlay and a.text_overlay.lower() == fallback.text_overlay.lower()
                    for a in assets
                ):
                    continue
                overlay_count += 1
                fallback.id = f"s{absolute + 1:02d}_o{overlay_count}"
                assets.append(fallback)

            assets.extend(heuristic_sfx)
            segment.assets = assets

    # -- public API ---------------------------------------------------------

    def plan_global_assets(self, total_duration: float) -> list[Asset]:
        """Assets that span the whole video (music bed)."""
        planner = self.planner or HeuristicPlanner()
        return [planner.music_asset(total_duration)]

    def analyze_all_segments(self, segments: list[Segment]) -> list[Segment]:
        """Plan assets for every beat, using heuristics and optionally an LLM."""
        planner = HeuristicPlanner(full_text=" ".join(segment.text for segment in segments))
        self.planner = planner

        previous_description = ""
        for index, segment in enumerate(segments):
            previous = segments[index - 1] if index > 0 else None
            next_segment = segments[index + 1] if index + 1 < len(segments) else None
            segment.assets = planner.plan_segment(
                segment,
                index,
                len(segments),
                previous=previous,
                next_segment=next_segment,
                previous_description=previous_description,
            )
            base = next((a for a in segment.assets if a.layer == "base"), None)
            if base is not None:
                previous_description = base.description

        if not self._llm_available():
            return segments

        for offset in range(0, len(segments), BATCH_SIZE):
            if self._llm_failed:
                logger.warning("LLM disabled after a failure; remaining beats keep heuristic planning")
                break
            batch = segments[offset:offset + BATCH_SIZE]
            slots = self._plan_batch(segments, batch, offset)
            if slots:
                self._apply_slots(segments, batch, offset, slots)

        return segments
