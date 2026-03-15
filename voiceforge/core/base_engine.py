"""Abstract base class for all TTS engines."""

from abc import ABC, abstractmethod
from typing import AsyncIterator, Optional
from pathlib import Path

from .types import (
    TTSRequest, TTSResponse, VoiceProfile,
    VoiceCloneRequest, EngineConfig, EngineType
)


class BaseTTSEngine(ABC):
    """Base class for all TTS engines in VoiceForge."""

    def __init__(self, config: EngineConfig):
        self.config = config
        self._initialized = False
        self._model = None

    @property
    def engine_type(self) -> EngineType:
        return self.config.engine_type

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @abstractmethod
    async def initialize(self) -> None:
        pass

    @abstractmethod
    async def synthesize(self, request: TTSRequest) -> TTSResponse:
        pass

    @abstractmethod
    async def stream(self, request: TTSRequest) -> AsyncIterator[bytes]:
        pass

    @abstractmethod
    async def clone_voice(self, request: VoiceCloneRequest) -> VoiceProfile:
        pass

    async def shutdown(self) -> None:
        self._initialized = False
        self._model = None

    def supports_language(self, lang: str) -> bool:
        return lang in [l.value for l in self.config.supported_languages]

    def supports_streaming(self) -> bool:
        return self.config.supports_streaming

    def supports_emotions(self) -> bool:
        return self.config.supports_emotions

    def _detect_device(self) -> str:
        if self.config.device != "auto":
            return self.config.device
        try:
            import torch
            if torch.backends.mps.is_available():
                return "mps"
            elif torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"
