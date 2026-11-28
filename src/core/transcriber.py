"""Audio/video transcription using faster-whisper."""
from __future__ import annotations

import logging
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

    def split_into_semantic_units(self, transcription: TranscriptionResult) -> list[Segment]:
        """Split transcription into semantic units (sentences/thoughts)."""
        from .models import Segment

        # Simple heuristic: group Whisper segments by punctuation and pause
        # TODO: Replace with LLM-based segmentation for better results
        units = []
        current_text = []
        current_start = None
        current_end = None
        unit_id = 0

        for seg in transcription.segments:
            text = seg["text"].strip()
            if not text:
                continue

            if current_start is None:
                current_start = seg["start"]

            current_text.append(text)
            current_end = seg["end"]

            # Check if this segment ends with sentence-ending punctuation
            if text.rstrip()[-1] in ".!?。！？":
                # Check pause to next segment (if any)
                units.append(Segment(
                    id=f"seg_{unit_id:03d}",
                    start=current_start,
                    end=current_end,
                    text=" ".join(current_text),
                ))
                unit_id += 1
                current_text = []
                current_start = None
                current_end = None

        # Flush remaining
        if current_text:
            units.append(Segment(
                id=f"seg_{unit_id:03d}",
                start=current_start or 0,
                end=current_end or transcription.duration,
                text=" ".join(current_text),
            ))

        # Merge very short units (< 1.5s) with next
        merged = []
        i = 0
        while i < len(units):
            if i + 1 < len(units) and (units[i].end - units[i].start) < 1.5:
                # Merge with next
                merged.append(Segment(
                    id=f"seg_{len(merged):03d}",
                    start=units[i].start,
                    end=units[i + 1].end,
                    text=units[i].text + " " + units[i + 1].text,
                ))
                i += 2
            else:
                merged.append(units[i])
                i += 1

        # Re-assign IDs
        for idx, unit in enumerate(merged):
            unit.id = f"seg_{idx:03d}"

        logger.info(f"Split into {len(merged)} semantic units")
        return merged