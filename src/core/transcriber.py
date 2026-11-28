"""Audio/video transcription using faster-whisper."""
from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from faster_whisper import WhisperModel

from .models import AnalysisConfig, TranscriptionResult, WhisperModel as WhisperModelEnum

if TYPE_CHECKING:
    from .models import Segment

logger = logging.getLogger(__name__)


class Transcriber:
    """Handles audio extraction and transcription."""

    def __init__(self, config: AnalysisConfig):
        self.config = config
        self._model: WhisperModel | None = None

    def _get_model(self) -> WhisperModel:
        """Lazy-load Whisper model."""
        if self._model is None:
            # Handle both enum and string (pydantic use_enum_values=True can coerce)
            whisper_model = self.config.whisper_model
            model_name = whisper_model.value if hasattr(whisper_model, 'value') else whisper_model
            device = self.config.device
            compute_type = self.config.compute_type

            logger.info(f"Loading Whisper model: {model_name} on {device} ({compute_type})")
            self._model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
            )
        return self._model

    def extract_audio(self, input_path: Path, output_path: Path) -> Path:
        """Extract audio from video file using ffmpeg."""
        if input_path.suffix.lower() in {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus"}:
            # Already audio, just copy/convert to wav
            cmd = [
                "ffmpeg", "-y", "-i", str(input_path),
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(output_path)
            ]
        else:
            # Video file, extract audio
            cmd = [
                "ffmpeg", "-y", "-i", str(input_path),
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(output_path)
            ]

        logger.debug(f"Running ffmpeg: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {result.stderr}")

        return output_path

    def get_duration(self, path: Path) -> float:
        """Get media duration in seconds using ffprobe."""
        cmd = [
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration", "-of", "default=noprint_wrappers=1:nokey=1",
            str(path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe failed: {result.stderr}")
        return float(result.stdout.strip())

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        """Transcribe audio file with word-level timestamps."""
        model = self._get_model()
        language = self.config.language

        logger.info(f"Transcribing {audio_path} (language: {language or 'auto'})")

        segments, info = model.transcribe(
            str(audio_path),
            language=language,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )

        # Collect all segments
        all_segments = []
        full_text = []
        for segment in segments:
            seg_dict = {
                "id": segment.id,
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
                "words": [
                    {"word": w.word, "start": w.start, "end": w.end, "probability": w.probability}
                    for w in (segment.words or [])
                ] if segment.words else [],
            }
            all_segments.append(seg_dict)
            full_text.append(segment.text.strip())

        return TranscriptionResult(
            language=info.language,
            duration=info.duration,
            segments=all_segments,
            text=" ".join(full_text),
        )

    # -- beat segmentation -------------------------------------------------

    # Tokens that must be glued to the previous word instead of becoming a beat.
    _CLITIC_RE = re.compile(r"^'(s|t|re|ve|ll|d|m)$", re.IGNORECASE)
    _NUM_FRAGMENT_RE = re.compile(r"^[,.]\d")
    _PUNCT_ONLY_RE = re.compile(r"^[^\wÀ-ÿ]+$")
    _CURRENCY_TOKENS = {"%", "€", "$", "£", "°"}
    _FUNCTION_WORDS = {
        "a", "an", "the", "of", "to", "in", "on", "at", "for", "with", "and", "or",
        "but", "that", "this", "these", "those", "is", "was", "were", "be", "been",
        "being", "it", "its", "he", "she", "they", "we", "you", "i", "my", "your",
        "his", "her", "their", "our", "as", "by", "from", "into", "over", "under",
        "about", "than", "then", "so", "if", "when", "while", "until", "because",
        "who", "what", "which", "how", "why", "where", "do", "does", "did", "have",
        "has", "had", "will", "would", "can", "could", "should", "may", "might", "must",
    }
    _BOUNDARY_MARKERS = {
        "so", "but", "then", "now", "well", "and", "because", "when", "while",
        "until", "in", "at", "from", "for", "with", "meanwhile", "however", "finally",
    }
    _SENTENCE_END_RE = re.compile(r"[.!?…。！？][\"'”’)]?$")

    @classmethod
    def _collect_words(cls, transcription: TranscriptionResult) -> list[dict]:
        """Flatten Whisper word timestamps and repair fragmented tokens."""
        raw: list[dict] = []
        for seg in transcription.segments:
            for word in seg.get("words", []) or []:
                token = (word.get("word") or "").strip()
                if token:
                    raw.append({
                        "word": token,
                        "start": float(word.get("start", seg.get("start", 0.0))),
                        "end": float(word.get("end", seg.get("end", 0.0))),
                    })

        words: list[dict] = []
        for word in raw:
            token = word["word"]
            previous = words[-1]["word"] if words else ""
            glue = False
            if words:
                if cls._NUM_FRAGMENT_RE.match(token):
                    glue = True
                elif token.lower() in cls._CURRENCY_TOKENS:
                    glue = True
                elif cls._CLITIC_RE.match(token):
                    glue = True
                elif cls._PUNCT_ONLY_RE.match(token):
                    glue = True
                elif token.startswith(("'", "’")) and previous and previous[-1].isalpha():
                    glue = True
                elif previous.endswith("-"):
                    glue = True
                elif len(previous) == 1 and previous.isupper() and token.startswith(("'", "’")):
                    glue = True
            if glue:
                words[-1]["word"] += token if token.startswith(("'", "’")) or cls._PUNCT_ONLY_RE.match(token) else " " + token
                words[-1]["end"] = word["end"]
            else:
                words.append(dict(word))

        # Whisper can emit a punctuation-only first token; attach it forward.
        while words and cls._PUNCT_ONLY_RE.match(words[0]["word"]):
            if len(words) > 1:
                words[1]["word"] = words[0]["word"] + words[1]["word"]
                words[1]["start"] = words[0]["start"]
                words.pop(0)
            else:
                words[0]["word"] = words[0]["word"].strip()
                if not words[0]["word"]:
                    words.pop(0)
        return words

    @classmethod
    def _is_dangling(cls, token: str) -> bool:
        cleaned = re.sub(r"[^\wÀ-ÿ]", "", token).lower()
        return cleaned in cls._FUNCTION_WORDS and not cls._SENTENCE_END_RE.search(token)

    @classmethod
    def _is_number_token(cls, token: str) -> bool:
        return bool(re.fullmatch(r"[$€£]?\d[\d.,]*%?", token))

    @classmethod
    def _is_year_token(cls, token: str) -> bool:
        return bool(re.fullmatch(r"(19|20)\d{2}[.,;:]?", token))

    @classmethod
    def _boundary_score(cls, words: list[dict], index: int, start: int) -> float:
        word = words[index]
        next_word = words[index + 1]
        elapsed = word["end"] - words[start]["start"]
        gap = next_word["start"] - word["end"]
        next_clean = re.sub(r"[^\wÀ-ÿ]", "", next_word["word"]).lower()
        score = 0.0

        if cls._SENTENCE_END_RE.search(word["word"]):
            score += 3.0
        elif re.search(r"[,;:]$", word["word"]):
            score += 1.2
        if cls._is_year_token(word["word"]):
            score += 1.4
        elif cls._is_number_token(word["word"]):
            score += 1.0
        if next_clean in cls._BOUNDARY_MARKERS:
            score += 1.6
        if gap >= 0.60:
            score += 2.5
        elif gap >= 0.40:
            score += 1.2
        elif gap >= 0.25:
            score += 0.4
        if next_word["word"][:1].isupper() and elapsed >= 1.2:
            score += 1.2
        if elapsed >= 2.4:
            score += 0.4
        if elapsed < 1.6:
            score -= 1.5
        if next_clean in cls._FUNCTION_WORDS:
            score -= 0.8
        return score

    @classmethod
    def _group_words(cls, words: list[dict]) -> list[tuple[int, int]]:
        """Group words into 1.5-4.5s contiguous beats at natural boundaries."""
        groups: list[tuple[int, int]] = []
        start = 0
        best: tuple[float, int] | None = None
        index = 0

        while index < len(words):
            word = words[index]
            elapsed = word["end"] - words[start]["start"]
            count = index - start + 1
            is_last = index == len(words) - 1

            if not is_last:
                score = cls._boundary_score(words, index, start)
                natural = not cls._is_dangling(word["word"])
                if elapsed >= 1.4 and natural and (best is None or score > best[0]):
                    best = (score, index)

            force = False
            if elapsed >= 4.5 or count >= 12:
                force = True
            elif not is_last and elapsed >= 1.0:
                gap = words[index + 1]["start"] - word["end"]
                if gap >= 0.9:
                    force = True
                elif cls._SENTENCE_END_RE.search(word["word"]) and gap >= 0.3 and elapsed >= 1.2:
                    force = True

            if is_last:
                groups.append((start, index))
                break

            if force:
                end = index
                if best is not None and best[0] > -0.5 and elapsed < 4.5:
                    end = best[1]
                # Never end on a dangling function word if a later word exists.
                while end < index and cls._is_dangling(words[end]["word"]):
                    end += 1
                groups.append((start, end))
                start = end + 1
                index = start
                best = None
                continue

            index += 1

        return groups

    @staticmethod
    def _group_times(
        groups: list[tuple[int, int]], words: list[dict], duration: float
    ) -> list[tuple[float, float]]:
        times: list[tuple[float, float]] = []
        for position, (first, last) in enumerate(groups):
            if position == 0:
                start = 0.0
            else:
                previous_end = words[groups[position - 1][1]]["end"]
                start = (previous_end + words[first]["start"]) / 2
                start = max(previous_end, min(start, words[first]["start"]))
            if position == len(groups) - 1:
                end = min(duration, words[last]["end"] + 0.5) if duration else words[last]["end"] + 0.5
            else:
                end = (words[last]["end"] + words[groups[position + 1][0]]["start"]) / 2
            if end <= start:
                end = start + 0.1
            times.append((round(start, 2), round(end, 2)))
        return times

    def split_into_semantic_units(self, transcription: TranscriptionResult) -> list[Segment]:
        """Split the transcript into shot-sized beats with word timestamps."""
        from .models import Segment

        words = self._collect_words(transcription)
        if len(words) < 2:
            # Fallback: use Whisper segments as-is.
            units = [
                Segment(
                    id=f"seg_{i:03d}",
                    start=float(seg.get("start", 0.0)),
                    end=float(seg.get("end", 0.0)),
                    text=(seg.get("text") or "").strip(),
                )
                for i, seg in enumerate(transcription.segments)
                if (seg.get("text") or "").strip()
            ]
            logger.info(f"Split into {len(units)} semantic units (segment fallback)")
            return units

        groups = self._group_words(words)
        times = self._group_times(groups, words, transcription.duration)

        units: list[Segment] = []
        for (first, last), (start, end) in zip(groups, times):
            text = " ".join(word["word"] for word in words[first:last + 1]).strip()
            if not text:
                continue
            units.append(Segment(
                id=f"seg_{len(units):03d}",
                start=start,
                end=end,
                text=text,
            ))

        # Merge beats shorter than 0.8s into the previous/next one.
        merged: list[Segment] = []
        for unit in units:
            if merged and (unit.end - unit.start) < 0.8:
                previous = merged[-1]
                previous.end = unit.end
                previous.text = f"{previous.text} {unit.text}".strip()
            elif merged and (merged[-1].end - merged[-1].start) < 0.8:
                previous = merged[-1]
                previous.end = unit.end
                previous.text = f"{previous.text} {unit.text}".strip()
            else:
                merged.append(unit)

        for idx, unit in enumerate(merged):
            unit.id = f"seg_{idx:03d}"

        logger.info(f"Split into {len(merged)} semantic beats")
        return merged