"""LLM-based content analysis and asset planning."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

import ollama
import requests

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
    from .models import AssetListProject

logger = logging.getLogger(__name__)


# System prompt for context analysis
CONTEXT_ANALYSIS_PROMPT = """You are a video production assistant. Analyze the transcript segment and identify:
1. Main topic/subject
2. Speaker's intent (what they're trying to achieve: explain, demo, compare, hook, conclude, etc.)
3. Mood/tone (energetic, calm, serious, excited, educational, storytelling, etc.)
4. Visual cues that would naturally accompany this content

Return JSON only:
{
  "topic": "string",
  "intent": "string",
  "mood": "string",
  "visual_cues": ["cue1", "cue2", ...]
}"""


# System prompt for asset planning
ASSET_PLANNING_PROMPT = """You are a video production planner. Given a transcript segment with its context, plan the precise visual/audio assets needed.

For EACH asset, specify:
- type: clip | image | logo | png | sfx | music | footage
- role: broll | aroll | overlay | transition | background | face
- description: PRECISE, actionable description (e.g., "Terminal showing 'npm run build' command with success output" NOT "coding footage")
- rationale: WHY this asset is needed at this EXACT timestamp - what the speaker is saying that makes this visual necessary (e.g., "Speaker says 'as you can see the build succeeds' - need to show the success message on screen")
- keywords: 3-5 search terms for stock sites (Pexels, Pixabay, Unsplash, Storyblocks)
- duration_est: estimated seconds needed
- priority: high | medium | low
- suggested_sources: ["screen-record", "pexels", "pixabay", "unsplash", "storyblocks", "self-record", "archive", "generate-ai"]
- notes: any special requirements

Return JSON array only:
[
  {
    "type": "clip",
    "role": "broll",
    "description": "Precise description",
    "rationale": "Speaker says X at this moment, so we need to show Y",
    "keywords": ["kw1", "kw2", "kw3"],
    "duration_est": 4.5,
    "priority": "high",
    "suggested_sources": ["screen-record", "pexels"],
    "notes": "Record own screen for authenticity"
  }
]"""


class LLMAnalyzer:
    """Analyzes transcript segments and plans assets using LLM."""

    def __init__(self, config: AnalysisConfig):
        self.config = config
        self._client = None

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
                options={"temperature": 0.3, "num_predict": 1024},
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
            "temperature": 0.3,
            "max_tokens": 1024,
        }
        resp = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=data, timeout=60)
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
            "temperature": 0.3,
            "max_tokens": 1024,
        }
        resp = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=data, timeout=60)
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]

    def _check_ollama_available(self) -> bool:
        """Check if Ollama server is reachable."""
        try:
            import requests
            resp = requests.get(f"{self.config.ollama_host}/api/tags", timeout=2)
            return resp.status_code == 200
        except Exception:
            return False

    def _call_llm(self, system: str, user: str) -> str:
        engine = self.config.llm_engine
        if engine == LLMEngine.OLLAMA:
            if not self._check_ollama_available():
                logger.warning("Ollama not available, falling back to heuristics")
                raise RuntimeError("Ollama not available")
            return self._call_ollama(self.config.ollama_model, system, user)
        elif engine == LLMEngine.OPENAI:
            return self._call_openai(system, user)
        elif engine == LLMEngine.ANTHROPIC:
            return self._call_anthropic(system, user)
        else:
            raise ValueError(f"Unknown LLM engine: {engine}")

    @staticmethod
    def _parse_json_response(response: str) -> dict | list:
        """Extract JSON from LLM response, handling markdown code blocks."""
        # Try to find JSON in markdown code blocks
        match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", response, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        # Try direct parse
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to find first { or [
            start = min(
                (i for i, c in enumerate(response) if c in "{["),
                default=-1
            )
            if start >= 0:
                return json.loads(response[start:])
            raise

    def analyze_segment_context(self, segment: Segment) -> Segment:
        """Analyze a single segment for topic, intent, mood, visual cues."""
        if self.config.llm_engine == LLMEngine.NONE:
            return self._heuristic_context(segment)

        user_prompt = f"""Segment text: "{segment.text}"
Time: {segment.start:.1f}s - {segment.end:.1f}s
Duration: {segment.end - segment.start:.1f}s"""

        try:
            response = self._call_llm(CONTEXT_ANALYSIS_PROMPT, user_prompt)
            result = self._parse_json_response(response)

            segment.topic = result.get("topic", "")
            segment.intent = result.get("intent", "")
            segment.mood = result.get("mood", "")
            segment.visual_cues = result.get("visual_cues", [])

            logger.debug(f"Context for {segment.id}: {segment.topic} / {segment.intent}")
        except Exception as e:
            logger.warning(f"LLM context analysis failed for {segment.id}: {e}")
            segment = self._heuristic_context(segment)

        return segment

    def _heuristic_context(self, segment: Segment) -> Segment:
        """Fallback heuristic context analysis."""
        text = segment.text.lower()
        # Simple keyword-based classification
        if any(w in text for w in ["prima", "first", "inizio", "start", "oggi", "today", "vi mostro", "show you"]):
            segment.intent = "hook"
            segment.mood = "energetic"
        elif any(w in text for w in ["quindi", "therefore", "conclusione", "conclusion", "infine", "finally", "riassumo"]):
            segment.intent = "conclusion"
            segment.mood = "calm"
        elif any(w in text for w in ["come", "how", "spiego", "explain", "dimostro", "demo", "vediamo", "let's see"]):
            segment.intent = "explanation"
            segment.mood = "educational"
        elif any(w in text for w in ["confronto", "compare", "versus", "vs", "differenza", "difference"]):
            segment.intent = "comparison"
            segment.mood = "analytical"
        else:
            segment.intent = "narration"
            segment.mood = "neutral"

        # Topic from first nouns (very naive)
        words = text.split()
        segment.topic = " ".join(words[:5]) + "..."

        return segment

    def plan_assets_for_segment(self, segment: Segment) -> list[Asset]:
        """Plan assets for a segment based on its context."""
        if self.config.llm_engine == LLMEngine.NONE:
            return self._heuristic_assets(segment)

        user_prompt = f"""Segment: "{segment.text}"
Topic: {segment.topic}
Intent: {segment.intent}
Mood: {segment.mood}
Visual cues: {', '.join(segment.visual_cues) or 'none'}
Duration: {segment.end - segment.start:.1f}s"""

        try:
            response = self._call_llm(ASSET_PLANNING_PROMPT, user_prompt)
            assets_data = self._parse_json_response(response)

            assets = []
            for i, ad in enumerate(assets_data):
                asset = Asset(
                    id=f"{segment.id}_a{i:02d}",
                    type=AssetType(ad.get("type", "clip")),
                    role=AssetRole(ad.get("role", "broll")),
                    description=ad.get("description", ""),
                    rationale=ad.get("rationale", ""),
                    keywords=ad.get("keywords", []),
                    duration_est=float(ad.get("duration_est", segment.end - segment.start)),
                    priority=Priority(ad.get("priority", "medium")),
                    suggested_sources=ad.get("suggested_sources", []),
                    notes=ad.get("notes", ""),
                    status=AssetStatus.NEED,
                )
                assets.append(asset)

            logger.debug(f"Planned {len(assets)} assets for {segment.id}")
            return assets

        except Exception as e:
            logger.warning(f"LLM asset planning failed for {segment.id}: {e}")
            return self._heuristic_assets(segment)

    def _heuristic_assets(self, segment: Segment) -> list[Asset]:
        """Fallback heuristic asset planning."""
        assets = []
        duration = segment.end - segment.start

        # Base asset based on intent
        if segment.intent in ("hook", "explanation", "demo"):
            assets.append(Asset(
                id=f"{segment.id}_a00",
                type=AssetType.CLIP,
                role=AssetRole.BROLL,
                description=f"Visual demonstration of: {segment.text[:80]}",
                rationale=f"Speaker is explaining/demonstrating: '{segment.text[:100]}' - visual needed to illustrate",
                keywords=[segment.topic.split()[0]] if segment.topic else ["generic"],
                duration_est=duration,
                priority=Priority.HIGH,
                suggested_sources=["screen-record", "pexels"],
                notes="Record screen or find relevant b-roll",
            ))
        elif segment.intent == "comparison":
            assets.append(Asset(
                id=f"{segment.id}_a00",
                type=AssetType.IMAGE,
                role=AssetRole.OVERLAY,
                description="Side-by-side comparison graphic",
                rationale="Speaker is comparing options - visual comparison helps viewer understand differences",
                keywords=["comparison", "vs", "split screen"],
                duration_est=duration,
                priority=Priority.HIGH,
                suggested_sources=["generate-ai", "self-create"],
            ))

        # Always suggest face camera for talking segments > 5s if no face assets yet
        if duration > 5 and segment.intent in ("explanation", "narration", "conclusion"):
            assets.append(Asset(
                id=f"{segment.id}_face",
                type=AssetType.FOOTAGE,
                role=AssetRole.FACE,
                description="Talking head / face camera",
                rationale="Speaker is addressing audience directly - face builds connection and trust",
                keywords=["talking head", "person speaking"],
                duration_est=duration,
                priority=Priority.MEDIUM,
                suggested_sources=["self-record"],
                notes="Record face cam if not already available",
            ))

        return assets

    def analyze_all_segments(self, segments: list[Segment]) -> list[Segment]:
        """Analyze all segments and plan assets."""
        for segment in segments:
            segment = self.analyze_segment_context(segment)
            segment.assets = self.plan_assets_for_segment(segment)
        return segments