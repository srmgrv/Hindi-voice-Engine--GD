"""IndicF5 Engine - HIGH QUALITY HINDI BATCH."""

import asyncio
import io
import time
import logging
import wave
from typing import AsyncIterator, Optional
from pathlib import Path

import numpy as np

from ..core.base_engine import BaseTTSEngine
from ..core.types import (
    TTSRequest, TTSResponse, VoiceProfile, VoiceCloneRequest,
    EngineConfig, EngineType, Emotion, Language, AudioFormat
)

logger = logging.getLogger(__name__)


class IndicF5Engine(BaseTTSEngine):
    def __init__(self, config=None):
        if config is None:
            config = EngineConfig(
                engine_type=EngineType.INDIC_F5, enabled=True, priority=70,
                supports_streaming=False, supports_emotions=False,
                supported_languages=[Language.HINDI, Language.ENGLISH, Language.HINGLISH],
            )
        super().__init__(config)
        self._sample_rate = 24000

    async def initialize(self):
        if self._initialized:
            return
        logger.info("Initializing IndicF5 engine...")
        try:
            from f5_tts.api import F5TTS
            device = self._detect_device()
            self._model = F5TTS(model_type="F5-TTS", ckpt_file="",
                              device=device if device != "mps" else "cpu")
            self._initialized = True
            logger.info("IndicF5 initialized!")
        except ImportError as e:
            raise RuntimeError(f"f5-tts not installed. Run: pip install f5-tts\nError: {e}")

    async def synthesize(self, request):
        if not self._initialized:
            await self.initialize()
        start_time = time.time()
        ref_audio = str(request.voice.reference_audio) if request.voice and request.voice.reference_audio else ""
        ref_text = request.voice.description if request.voice else ""
        wav, sr, _ = self._model.infer(ref_file=ref_audio, ref_text=ref_text or "",
                                       gen_text=request.text, speed=request.speed)
        wav_array = np.array(wav, dtype=np.float32).flatten()
        audio_bytes = self._to_bytes(wav_array, sr)
        latency = (time.time() - start_time) * 1000
        duration = len(wav_array) / sr
        return TTSResponse(audio_data=audio_bytes, sample_rate=sr, format=request.format,
                         duration_seconds=duration, engine_used="indic_f5", latency_ms=latency)

    async def stream(self, request):
        logger.warning("IndicF5 does not support streaming. Using full synthesis.")
        response = await self.synthesize(request)
        yield response.audio_data

    async def clone_voice(self, request):
        if not request.reference_audio_paths:
            raise ValueError("Reference audio required")
        ref_path = request.reference_audio_paths[0]
        return VoiceProfile(name=request.name, reference_audio=ref_path,
                          language=request.language,
                          description=request.description or f"IndicF5 clone from {ref_path.name}")

    def _to_bytes(self, wav_array, sr):
        buffer = io.BytesIO()
        wav_int16 = (np.clip(wav_array, -1, 1) * 32767).astype(np.int16)
        with wave.open(buffer, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(wav_int16.tobytes())
        buffer.seek(0)
        return buffer.read()
