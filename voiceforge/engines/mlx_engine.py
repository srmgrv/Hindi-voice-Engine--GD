"""MLX-Audio Engine - APPLE SILICON OPTIMIZED."""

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

MLX_MODELS = {
    "cosyvoice": "mlx-community/CosyVoice2-0.5B-bf16",
    "kokoro": "mlx-community/Kokoro-82M-bf16",
    "csm": "mlx-community/csm-1b",
}

EMOTION_INSTRUCTIONS = {
    Emotion.NEUTRAL: "", Emotion.HAPPY: "Speak in a happy and cheerful tone.",
    Emotion.SAD: "Speak in a melancholic and sad tone.",
    Emotion.ANGRY: "Speak in an angry and forceful tone.",
    Emotion.EXCITED: "Speak with great excitement and energy.",
    Emotion.CALM: "Speak in a calm and soothing tone.",
    Emotion.SURPRISED: "Speak with surprise and wonder.",
    Emotion.WHISPER: "Speak in a soft whisper.",
    Emotion.SARCASTIC: "Speak with a sarcastic tone.",
}


class MLXAudioEngine(BaseTTSEngine):
    def __init__(self, config=None):
        if config is None:
            config = EngineConfig(
                engine_type=EngineType.MLX_AUDIO, enabled=True, device="mps",
                priority=90, supports_streaming=True, supports_emotions=True,
                supported_languages=[Language.HINDI, Language.ENGLISH, Language.HINGLISH],
            )
        super().__init__(config)
        self._model_name = config.model_path or MLX_MODELS["cosyvoice"]
        self._sample_rate = 24000

    async def initialize(self):
        if self._initialized:
            return
        logger.info(f"Initializing MLX-Audio engine...")
        try:
            from mlx_audio.tts import generate as mlx_generate
            from mlx_audio.tts.utils import load_model
            self._model = load_model(self._model_name)
            self._generate_fn = mlx_generate
            self._initialized = True
            logger.info("MLX-Audio initialized!")
        except ImportError as e:
            raise RuntimeError(f"mlx-audio not installed. Run: pip install mlx-audio\nError: {e}")

    async def synthesize(self, request):
        if not self._initialized:
            await self.initialize()
        start_time = time.time()
        from mlx_audio.tts import generate as mlx_generate
        gen_kwargs = {"model": self._model_name, "text": request.text, "speed": request.speed}
        if request.voice and request.voice.reference_audio:
            gen_kwargs["ref_audio"] = str(request.voice.reference_audio)
        emotion_inst = EMOTION_INSTRUCTIONS.get(request.emotion, "")
        if emotion_inst:
            gen_kwargs["instruct_text"] = emotion_inst
        audio = mlx_generate(**gen_kwargs)
        wav_array = audio.numpy() if hasattr(audio, 'numpy') else np.array(audio, dtype=np.float32)
        audio_bytes = self._to_bytes(wav_array.flatten(), self._sample_rate)
        latency = (time.time() - start_time) * 1000
        duration = len(wav_array.flatten()) / self._sample_rate
        return TTSResponse(audio_data=audio_bytes, sample_rate=self._sample_rate,
                         format=request.format, duration_seconds=duration,
                         engine_used="mlx_audio", latency_ms=latency)

    async def stream(self, request):
        if not self._initialized:
            await self.initialize()
        sentences = re.split(r'[।.!?]+', request.text)
        for s in [s.strip() for s in sentences if s.strip()]:
            sub = TTSRequest(text=s, voice=request.voice, language=request.language,
                           emotion=request.emotion, speed=request.speed, format=request.format)
            response = await self.synthesize(sub)
            yield response.audio_data
            await asyncio.sleep(0.01)

    async def clone_voice(self, request):
        if not request.reference_audio_paths:
            raise ValueError("Reference audio required")
        ref_path = request.reference_audio_paths[0]
        return VoiceProfile(name=request.name, reference_audio=ref_path,
                          language=request.language,
                          description=request.description or f"MLX clone from {ref_path.name}")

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
