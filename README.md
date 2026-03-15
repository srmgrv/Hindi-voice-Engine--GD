# VoiceForge - Hindi Voice Engine

Local Hindi/English/Hinglish TTS engine with voice cloning, emotions, and human-like speech — runs entirely on your machine.

## Features

- **4 TTS Engines** with smart auto-routing (Chatterbox, XTTS v2, MLX-Audio, IndicF5)
- **Voice Cloning** — clone any voice from 5-10 seconds of audio
- **9 Emotions** — happy, sad, angry, excited, whisper, calm, fearful, surprised, neutral
- **3 Languages** — Hindi, English, Hinglish (code-mixed)
- **Humanizer Pipeline** — pitch variation, breathing sounds, room ambience, vocal fry, warmth EQ
- **Real-time Streaming** — WebSocket streaming with ~200ms first-chunk latency
- **OpenAI-Compatible API** — drop-in replacement via `/v1/audio/speech`
- **Apple Silicon Optimized** — MLX-Audio runs 40% faster on M-series chips

## Engine Comparison

| Engine | Streaming | Emotions | Hindi | Voice Clone | Best For |
|--------|-----------|----------|-------|-------------|----------|
| Chatterbox | No | Yes (dial) | Via Hinglish | Yes (5s) | Quality + emotions |
| XTTS v2 | Yes (200ms) | No | Native | Yes (6s) | Streaming + multilingual |
| MLX-Audio | No | Yes (instruction) | Yes | Yes | Apple Silicon speed |
| IndicF5 | No | No | Best | Yes | Hindi quality |

## Quick Start

### Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/Hindi-voice-Engine--GD.git
cd Hindi-voice-Engine--GD

# Install base
pip install -e .

# Install with specific engine
pip install -e ".[chatterbox]"   # Chatterbox (recommended)
pip install -e ".[xtts]"        # XTTS v2
pip install -e ".[mlx]"         # MLX-Audio (Apple Silicon)
pip install -e ".[indicf5]"     # IndicF5

# Install all engines
pip install -e ".[all]"

# Apple Silicon full setup
pip install -e ".[apple]"
```

### Apple Silicon Setup

```bash
chmod +x scripts/setup_apple_silicon.sh
./scripts/setup_apple_silicon.sh
```

### CLI Usage

```bash
# Generate Hindi speech
voiceforge speak "Namaste, aaj ka din bahut achha hai!" --language hi-en --emotion happy

# Clone a voice
voiceforge clone my_voice --audio reference.wav

# Speak with cloned voice
voiceforge speak "Hello!" --voice my_voice

# Start API server
voiceforge server --port 8000

# List engines
voiceforge engines

# List saved voices
voiceforge voices
```

### API Usage

Start the server:
```bash
voiceforge server
```

#### Synthesize Speech
```python
import httpx

resp = httpx.post("http://localhost:8000/synthesize", json={
    "text": "Meeting ke baad coffee chalein?",
    "language": "hi-en",
    "emotion": "happy",
    "humanize": True,
    "humanize_level": "moderate",
})
with open("output.wav", "wb") as f:
    f.write(resp.content)
```

#### OpenAI-Compatible Endpoint
```python
resp = httpx.post("http://localhost:8000/v1/audio/speech", json={
    "model": "voiceforge",
    "input": "Hello from VoiceForge!",
    "voice": "default",
})
```

#### WebSocket Streaming
```python
import websockets, asyncio

async def stream():
    async with websockets.connect("ws://localhost:8000/ws/stream") as ws:
        await ws.send('{"text": "Streaming test", "language": "hi-en"}')
        async for chunk in ws:
            # process audio chunks in real-time
            pass

asyncio.run(stream())
```

#### Voice Cloning
```bash
curl -X POST http://localhost:8000/voices/clone \
  -F "audio=@my_voice.wav" \
  -F "name=my_voice" \
  -F "language=hi"
```

### Docker

```bash
docker-compose up
# API available at http://localhost:8000
```

## Humanizer Pipeline

VoiceForge includes a post-processing pipeline that makes TTS output sound natural and human:

1. **Text Preprocessor** — adds breathing marks, micro-pauses, filler words, expands numbers/abbreviations
2. **Prosody Controller** — Hindi rhythm patterns, code-switch pauses, question intonation, emphasis detection
3. **TTS Engine** — actual speech generation
4. **Audio Humanizer** — pitch micro-variation, breathing overlay, room ambience, speed variation, vocal fry, warmth EQ

Three humanizer levels: `subtle`, `moderate` (default), `expressive`

## Project Structure

```
voiceforge/
├── core/
│   ├── types.py              # Data models (Language, Emotion, TTSRequest, etc.)
│   ├── base_engine.py        # Abstract TTS engine base class
│   ├── engine_manager.py     # Smart engine routing + pipeline
│   ├── text_preprocessor.py  # Breathing, pauses, filler words
│   ├── prosody.py            # Hindi rhythm & code-switch detection
│   ├── humanizer.py          # Audio post-processing
│   └── voice_manager.py      # Voice profile storage
├── engines/
│   ├── chatterbox_engine.py  # Chatterbox TTS (primary)
│   ├── xtts_engine.py        # Coqui XTTS v2
│   ├── mlx_engine.py         # MLX-Audio (Apple Silicon)
│   └── indicf5_engine.py     # IndicF5 TTS
├── api/
│   └── server.py             # FastAPI server + OpenAI endpoint
└── cli.py                    # Command-line interface
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/synthesize` | POST | Generate speech with full control |
| `/v1/audio/speech` | POST | OpenAI-compatible TTS |
| `/ws/stream` | WebSocket | Real-time audio streaming |
| `/voices/clone` | POST | Clone voice from audio |
| `/voices` | GET | List saved voices |
| `/engines` | GET | Engine status |
| `/health` | GET | Health check |

## Requirements

- Python 3.10+
- PyTorch 2.0+
- FFmpeg
- 8GB+ RAM (16GB recommended)
- Apple Silicon Mac (for MLX-Audio) or NVIDIA GPU (for CUDA engines)

## License

MIT License - see [LICENSE](LICENSE)
