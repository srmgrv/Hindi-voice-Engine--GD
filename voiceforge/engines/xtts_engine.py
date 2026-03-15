"""XTTS v2 Engine - STREAMING ENGINE with 200ms TTFC."""

import asyncio
import io
import time
import logging
import re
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
LANG_MAP = {Language.HINDI: "hi", Language.ENGLISH: "en", Language.HINGLISH: "hi"}


class XTTSEngine(BaseTTSEngine):
    def __init__(self, config=None):
        if config is None:
            config = EngineConfig(
                engine_type=EngineType.XTTS_V2, enabled=True, priority=80,
                supports_streaming=True, supports_emotions=True,
                supported_languages=[Language.HINDI, Language.ENGLISH, Language.HINGLISH],
            )
        super().__init__(config)
        self._sample_rate = 24000

    async def initialize(self):
        if self._initialized:
            return
        logger.info("Initializing XTTS v2 engine...")
        try:
            from TTS.api import TTS
            device_str = self._detect_device()
            if device_str == "mps":
                device_str = "cpu"
            self._model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device_str)
            self._initialized = True
            logger.info("XTTS v2 initialized!")
        except ImportError as e:
            raise RuntimeError(f"Coqui TTS not installed. Run: pip install TTS\nError: {e}")

    async def synthesize(self, request):
        if not self._initialized:
            await self.initialize()
        start_time = time.time()
        lang = LANG_MAP.get(request.language, "hi")
        speaker_wav = str(request.voice.reference_audio) if request.voice and request.voice.reference_audio else None
        kwargs = {"text": request.text, "language": lang, "speed": request.speed}
        if speaker_wav:
            kwargs["speaker_wav"] = speaker_wav
        wav = self._model.tts(**kwargs)
        wav_array = np.array(wav, dtype=np.float32)
        audio_bytes = self._to_bytes(wav_array, self._sample_rate)
        latency = (time.time() - start_time) * 1000
        duration = len(wav_array) / self._sample_rate
        return TTSResponse(audio_data=audio_bytes, sample_rate=self._sample_rate,
                         format=request.format, duration_seconds=duration,
                         engine_used="xtts_v2", latency_ms=latency)

    async def stream(self, request):
        if not self._initialized:
            await self.initialize()
        sentences = re.split(r'[।.!?]+', request.text)
        for s in [s.strip() for s in sentences if s.strip()]:
            sub = TTSRequest(text=s, voice=request.voice, language=request.language,
                           speed=request.speed, format=request.format)
            response = await self.synthesize(sub)
            yield response.audio_data
            await asyncio.sleep(0.01)

    async def clone_voice(self, request):
        if not request.reference_audio_paths:
            raise ValueError("Reference audio required")
        ref_path = request.reference_audio_paths[0]
        return VoiceProfile(name=request.name, reference_audio=ref_path,
                          language=request.language,
                          description=request.description or f"XTTS clone from {ref_path.name}")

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
