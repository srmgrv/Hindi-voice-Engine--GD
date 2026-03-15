"""Core type definitions for VoiceForge."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from pathlib import Path


class Language(str, Enum):
    HINDI = "hi"
    ENGLISH = "en"
    HINGLISH = "hi-en"


class Emotion(str, Enum):
    NEUTRAL = "neutral"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    EXCITED = "excited"
    CALM = "calm"
    SURPRISED = "surprised"
    WHISPER = "whisper"
    SARCASTIC = "sarcastic"


class AudioFormat(str, Enum):
    WAV = "wav"
    MP3 = "mp3"
    OGG = "ogg"
    FLAC = "flac"


class EngineType(str, Enum):
    CHATTERBOX = "chatterbox"
    XTTS_V2 = "xtts_v2"
    MLX_AUDIO = "mlx_audio"
    INDIC_F5 = "indic_f5"


@dataclass
class VoiceProfile:
    """Represents a cloned or configured voice."""
    name: str
    reference_audio: Optional[Path] = None
    language: Language = Language.HINDI
    description: str = ""
    embedding: Optional[bytes] = None
    fine_tuned_model_path: Optional[Path] = None


@dataclass
class TTSRequest:
    """A text-to-speech synthesis request."""
    text: str
    voice: Optional[VoiceProfile] = None
    language: Language = Language.HINDI
    emotion: Emotion = Emotion.NEUTRAL
    emotion_intensity: float = 0.5
    speed: float = 1.0
    pitch: float = 1.0
    engine: Optional[EngineType] = None
    format: AudioFormat = AudioFormat.WAV
    sample_rate: int = 24000
    stream: bool = False


@dataclass
class TTSResponse:
    """Response from TTS synthesis."""
    audio_data: bytes
    sample_rate: int = 24000
    format: AudioFormat = AudioFormat.WAV
    duration_seconds: float = 0.0
    engine_used: str = ""
    latency_ms: float = 0.0


@dataclass
class VoiceCloneRequest:
    """Request to clone a voice from reference audio."""
    name: str
    reference_audio_paths: list[Path] = field(default_factory=list)
    language: Language = Language.HINDI
    description: str = ""
    fine_tune: bool = False
    fine_tune_epochs: int = 50


@dataclass
class EngineConfig:
    """Configuration for a TTS engine."""
    engine_type: EngineType
    enabled: bool = True
    model_path: Optional[str] = None
    device: str = "auto"
    priority: int = 0
    max_concurrent: int = 2
    supports_streaming: bool = False
    supports_emotions: bool = False
    supported_languages: list[Language] = field(default_factory=lambda: [Language.HINDI, Language.ENGLISH])
