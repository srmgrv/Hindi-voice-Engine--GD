"""VoiceForge API Server - FastAPI with WebSocket streaming."""

import asyncio
import io
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..core.engine_manager import EngineManager
from ..core.voice_manager import VoiceManager
from ..core.humanizer import HumanizeLevel
from ..core.text_preprocessor import SpeakingStyle
from ..core.types import TTSRequest, VoiceCloneRequest, EngineType, Language, Emotion, AudioFormat

logger = logging.getLogger(__name__)

engine_manager = EngineManager(humanize=True, humanize_level=HumanizeLevel.MODERATE,
                               speaking_style=SpeakingStyle.CONVERSATIONAL)
voice_manager = VoiceManager()


class SynthesizeRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    voice: Optional[str] = Field(None)
    language: str = Field("hi")
    emotion: str = Field("neutral")
    emotion_intensity: float = Field(0.5, ge=0.0, le=1.0)
    speed: float = Field(1.0, ge=0.5, le=2.0)
    engine: Optional[str] = Field(None)
    format: str = Field("wav")
    stream: bool = Field(False)
    humanize: bool = Field(True)
    humanize_level: str = Field("moderate")
    speaking_style: str = Field("conversational")


class OpenAISpeechRequest(BaseModel):
    model: str = Field("voiceforge-1")
    input: str = Field(...)
    voice: str = Field("default")
    response_format: str = Field("wav")
    speed: float = Field(1.0, ge=0.25, le=4.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting VoiceForge...")
    engines = [
        ("chatterbox", lambda: __import__("voiceforge.engines.chatterbox_engine", fromlist=["ChatterboxEngine"]).ChatterboxEngine()),
        ("xtts_v2", lambda: __import__("voiceforge.engines.xtts_engine", fromlist=["XTTSEngine"]).XTTSEngine()),
        ("mlx_audio", lambda: __import__("voiceforge.engines.mlx_engine", fromlist=["MLXAudioEngine"]).MLXAudioEngine()),
        ("indic_f5", lambda: __import__("voiceforge.engines.indicf5_engine", fromlist=["IndicF5Engine"]).IndicF5Engine()),
    ]
    for name, create_fn in engines:
        try:
            engine = create_fn()
            engine_manager.register_engine(engine)
            await engine.initialize()
        except Exception as e:
            logger.warning(f"Engine {name} not available: {e}")
    yield
    await engine_manager.shutdown()


app = FastAPI(title="VoiceForge", description="Local Hindi/English/Hinglish Voice Engine", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
async def health():
    return {"status": "ok", "engines": engine_manager.available_engines}


@app.get("/engines")
async def list_engines():
    return engine_manager.engine_status


@app.get("/voices")
async def list_voices():
    return [{"name": v.name, "language": v.language.value, "description": v.description}
            for v in voice_manager.list_voices()]


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest):
    try:
        voice_profile = voice_manager.get_voice(req.voice) if req.voice else None
        tts_request = TTSRequest(
            text=req.text, voice=voice_profile, language=Language(req.language),
            emotion=Emotion(req.emotion), emotion_intensity=req.emotion_intensity,
            speed=req.speed, engine=EngineType(req.engine) if req.engine else None,
            format=AudioFormat(req.format), stream=req.stream)

        if req.stream:
            return StreamingResponse(_stream(tts_request), media_type="audio/wav")
        else:
            response = await engine_manager.synthesize(tts_request)
            return StreamingResponse(io.BytesIO(response.audio_data), media_type="audio/wav",
                                   headers={"X-Engine": response.engine_used,
                                           "X-Duration": str(response.duration_seconds),
                                           "X-Latency-Ms": str(round(response.latency_ms, 2))})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/audio/speech")
async def openai_speech(req: OpenAISpeechRequest):
    synth = SynthesizeRequest(text=req.input, voice=req.voice if req.voice != "default" else None,
                             format=req.response_format, speed=req.speed)
    return await synthesize(synth)


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = json.loads(await websocket.receive_text())
            synth = SynthesizeRequest(**data)
            voice_profile = voice_manager.get_voice(synth.voice) if synth.voice else None
            tts_req = TTSRequest(text=synth.text, voice=voice_profile, language=Language(synth.language),
                               emotion=Emotion(synth.emotion), speed=synth.speed, stream=True)
            chunks = 0
            async for chunk in engine_manager.stream(tts_req):
                await websocket.send_bytes(chunk)
                chunks += 1
            await websocket.send_text(json.dumps({"done": True, "chunks_sent": chunks}))
    except WebSocketDisconnect:
        pass


@app.post("/voices/clone")
async def clone_voice(name: str = Form(...), language: str = Form("hi"),
                     description: str = Form(""), audio: UploadFile = File(...)):
    upload_dir = Path("voices/_uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    audio_path = upload_dir / f"{name}_{audio.filename}"
    audio_path.write_bytes(await audio.read())
    validation = voice_manager.validate_reference_audio(audio_path)
    if not validation["valid"]:
        raise HTTPException(400, validation["error"])
    from ..core.types import VoiceCloneRequest
    request = VoiceCloneRequest(name=name, reference_audio_paths=[audio_path],
                               language=Language(language), description=description)
    profile = await engine_manager.clone_voice(request)
    voice_manager.save_voice(profile)
    return {"success": True, "voice": {"name": profile.name, "language": profile.language.value}}


async def _stream(request):
    async for chunk in engine_manager.stream(request):
        yield chunk
