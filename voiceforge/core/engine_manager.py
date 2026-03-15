"""
Engine Manager - Smart routing between TTS engines with HUMANIZER PIPELINE.
"""

import logging
from typing import AsyncIterator, Optional

from .base_engine import BaseTTSEngine
from .types import (
    TTSRequest, TTSResponse, VoiceProfile, VoiceCloneRequest,
    EngineConfig, EngineType, Language
)
from .text_preprocessor import TextPreprocessor, PreprocessConfig, SpeakingStyle
from .humanizer import AudioHumanizer, HumanizeLevel
from .prosody import ProsodyController

logger = logging.getLogger(__name__)


class EngineManager:
    """
    Manages multiple TTS engines with humanizer pipeline.

    Full Pipeline:
    1. Text Preprocessing (breathing marks, pauses, fillers)
    2. Prosody Analysis (Hindi rhythm, emphasis, code-switching)
    3. TTS Engine (actual speech generation)
    4. Audio Humanizer (pitch variation, breathing, warmth, reverb)
    """

    def __init__(self, humanize=True, humanize_level=HumanizeLevel.MODERATE,
                 speaking_style=SpeakingStyle.CONVERSATIONAL):
        self._engines: dict[EngineType, BaseTTSEngine] = {}
        self._initialized = False
        self.humanize_enabled = humanize
        self._preprocessor = TextPreprocessor(PreprocessConfig(style=speaking_style))
        self._humanizer = AudioHumanizer(humanize_level)
        self._prosody = ProsodyController()

    def register_engine(self, engine):
        self._engines[engine.engine_type] = engine
        logger.info(f"Registered engine: {engine.engine_type.value}")

    async def initialize_all(self):
        for engine_type, engine in self._engines.items():
            if engine.config.enabled:
                try:
                    await engine.initialize()
                    logger.info(f"Engine {engine_type.value} initialized")
                except Exception as e:
                    logger.warning(f"Failed to initialize {engine_type.value}: {e}")
                    engine.config.enabled = False
        self._initialized = True

    async def initialize_engine(self, engine_type):
        if engine_type in self._engines:
            await self._engines[engine_type].initialize()

    def get_engine(self, engine_type):
        return self._engines.get(engine_type)

    def select_best_engine(self, request):
        if request.engine:
            engine = self._engines.get(request.engine)
            if engine and engine.is_initialized and engine.config.enabled:
                return engine
            logger.warning(f"Requested engine {request.engine} not available, auto-selecting...")

        candidates = []
        for engine in self._engines.values():
            if not engine.config.enabled or not engine.is_initialized:
                continue
            score = engine.config.priority
            if request.stream and engine.supports_streaming():
                score += 50
            elif request.stream and not engine.supports_streaming():
                score -= 100
            if request.emotion != "neutral" and engine.supports_emotions():
                score += 30
            if engine.supports_language(request.language.value):
                score += 20
            candidates.append((score, engine))

        if not candidates:
            raise RuntimeError("No TTS engines available!")

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_engine = candidates[0][1]
        logger.info(f"Selected engine: {best_engine.engine_type.value} (score: {candidates[0][0]})")
        return best_engine

    async def synthesize(self, request):
        if self.humanize_enabled:
            original_text = request.text
            request.text = self._preprocess_text(request)
            logger.debug(f"Preprocessed: '{original_text[:40]}' -> '{request.text[:40]}'")

        engine = self.select_best_engine(request)
        response = await engine.synthesize(request)

        if self.humanize_enabled and response.audio_data:
            response.audio_data = self._humanizer.process_bytes(
                response.audio_data, sample_rate=response.sample_rate)
            logger.debug("Audio humanized successfully")

        return response

    async def stream(self, request):
        request.stream = True
        if self.humanize_enabled:
            request.text = self._preprocess_text(request)
        engine = self.select_best_engine(request)
        async for chunk in engine.stream(request):
            if self.humanize_enabled and chunk:
                chunk = self._humanizer.process_bytes(chunk)
            yield chunk

    def _preprocess_text(self, request):
        processed = self._preprocessor.process(
            text=request.text, language=request.language, emotion=request.emotion)
        markers = self._prosody.analyze(processed, request.language)
        processed = self._prosody.apply_markers(processed, markers)
        return processed

    async def clone_voice(self, request, engine_type=None):
        if engine_type:
            engine = self._engines.get(engine_type)
            if not engine:
                raise ValueError(f"Engine {engine_type} not registered")
        else:
            engine = self._engines.get(EngineType.CHATTERBOX) or next(
                (e for e in self._engines.values() if e.is_initialized), None)
        if not engine:
            raise RuntimeError("No engine available for voice cloning")
        return await engine.clone_voice(request)

    async def shutdown(self):
        for engine in self._engines.values():
            await engine.shutdown()
        logger.info("All engines shut down")

    @property
    def available_engines(self):
        return [e.engine_type.value for e in self._engines.values()
                if e.is_initialized and e.config.enabled]

    @property
    def engine_status(self):
        return {
            e.engine_type.value: {
                "enabled": e.config.enabled, "initialized": e.is_initialized,
                "priority": e.config.priority, "streaming": e.supports_streaming(),
                "emotions": e.supports_emotions(),
                "languages": [l.value for l in e.config.supported_languages],
            } for e in self._engines.values()
        }
