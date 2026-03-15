"""Chatterbox Multilingual Engine - PRIMARY ENGINE with emotions and voice cloning."""

import asyncio
import io
import time
import logging
import re
from typing import AsyncIterator, Optional
from pathlib import Path

from ..core.base_engine import BaseTTSEngine
from ..core.types import (
    TTSRequest, TTSResponse, VoiceProfile, VoiceCloneRequest,
    EngineConfig, EngineType, Emotion, Language, AudioFormat
)

logger = logging.getLogger(__name__)

EMOTION_INTENSITY_MAP = {
    Emotion.NEUTRAL: 0.3, Emotion.HAPPY: 0.7, Emotion.SAD: 0.6,
    Emotion.ANGRY: 0.8, Emotion.EXCITED: 0.9, Emotion.CALM: 0.2,
    Emotion.SURPRISED: 0.8, Emotion.WHISPER: 0.4, Emotion.SARCASTIC: 0.6,
}

EMOTION_PREFIXES = {
    Emotion.NEUTRAL: "", Emotion.HAPPY: "[happy] ", Emotion.SAD: "[sad] ",
    Emotion.ANGRY: "[angry] ", Emotion.EXCITED: "[excited] ",
    Emotion.CALM: "[calm] ", Emotion.SURPRISED: "[surprised] ",
    Emotion.WHISPER: "[whisper] ", Emotion.SARCASTIC: "[sarcastic] ",
}

LANG_MAP = {Language.HINDI: "hi", Language.ENGLISH: "en", Language.HINGLISH: "hi"}


class ChatterboxEngine(BaseTTSEngine):
    def __init__(self, config=None):
        if config is None:
            config = EngineConfig(
                engine_type=EngineType.CHATTERBOX, enabled=True, priority=100,
                supports_streaming=True, supports_emotions=True,
                supported_languages=[Language.HINDI, Language.ENGLISH, Language.HINGLISH],
            )
        super().__init__(config)
        self._device = None

    async def initialize(self):
        if self._initialized:
            return
        logger.info("Initializing Chatterbox engine...")
        try:
            import torch
            from chatterbox.tts import ChatterboxTTS
            self._device = self._detect_device()
            self._model = ChatterboxTTS.from_pretrained(device=self._device)
            self._initialized = True
            logger.info(f"Chatterbox initialized on {self._device}")
        except ImportError as e:
            raise RuntimeError(f"Chatterbox not installed. Run: pip install chatterbox-tts\nError: {e}")

    async def synthesize(self, request):
        if not self._initialized:
            await self.initialize()
        start_time = time.time()
        try:
            import torch
            import torchaudio
            text = EMOTION_PREFIXES.get(request.emotion, "") + request.text
            base_exag = EMOTION_INTENSITY_MAP.get(request.emotion, 0.5)
            exaggeration = base_exag * request.emotion_intensity * 2
            gen_kwargs = {"text": text, "exaggeration": exaggeration}
            if request.voice and request.voice.reference_audio:
                gen_kwargs["audio_prompt_path"] = str(request.voice.reference_audio)
            wav = self._model.generate(**gen_kwargs)
            buffer = io.BytesIO()
            if wav.dim() == 1:
                wav = wav.unsqueeze(0)
            torchaudio.save(buffer, wav.cpu(), self._model.sr, format="wav")
            buffer.seek(0)
            audio_bytes = buffer.read()
            latency = (time.time() - start_time) * 1000
            duration = wav.shape[-1] / self._model.sr
            return TTSResponse(audio_data=audio_bytes, sample_rate=self._model.sr,
                             format=request.format, duration_seconds=duration,
                             engine_used="chatterbox", latency_ms=latency)
        except Exception as e:
            logger.error(f"Chatterbox synthesis failed: {e}")
            raise

    async def stream(self, request):
        if not self._initialized:
            await self.initialize()
        sentences = re.split(r'[।.!?\n]+', request.text)
        for sentence in [s.strip() for s in sentences if s.strip()]:
            sub = TTSRequest(text=sentence, voice=request.voice, language=request.language,
                           emotion=request.emotion, emotion_intensity=request.emotion_intensity,
                           speed=request.speed, format=request.format)
            response = await self.synthesize(sub)
            yield response.audio_data
            await asyncio.sleep(0.01)

    async def clone_voice(self, request):
        if not self._initialized:
            await self.initialize()
        if not request.reference_audio_paths:
            raise ValueError("Reference audio required")
        ref_path = request.reference_audio_paths[0]
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference audio not found: {ref_path}")
        return VoiceProfile(name=request.name, reference_audio=ref_path,
                          language=request.language,
                          description=request.description or f"Clone from {ref_path.name}")
