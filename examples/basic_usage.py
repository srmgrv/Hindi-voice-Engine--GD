"""
VoiceForge - Basic Usage Examples
Run: python examples/basic_usage.py
"""

import asyncio
import httpx

BASE_URL = "http://localhost:8000"


# --- Example 1: Simple Hindi TTS ---
async def hindi_tts():
    """Generate Hindi speech."""
    async with httpx.AsyncClient() as client:
        resp = await client.post(f"{BASE_URL}/synthesize", json={
            "text": "Namaste, aaj ka din bahut achha hai!",
            "language": "hi-en",
            "emotion": "happy",
        }, timeout=30)
        with open("output_hindi.wav", "wb") as f:
            f.write(resp.content)
        print("Saved: output_hindi.wav")


# --- Example 2: Emotional Speech ---
async def emotional_speech():
    """Generate speech with different emotions."""
    emotions = ["happy", "sad", "angry", "excited", "whisper"]
    async with httpx.AsyncClient() as client:
        for emotion in emotions:
            resp = await client.post(f"{BASE_URL}/synthesize", json={
                "text": "Yeh ek test hai emotions ke liye.",
                "language": "hi-en",
                "emotion": emotion,
            }, timeout=30)
            with open(f"output_{emotion}.wav", "wb") as f:
                f.write(resp.content)
            print(f"Saved: output_{emotion}.wav")


# --- Example 3: Voice Cloning ---
async def clone_voice():
    """Clone a voice from reference audio."""
    async with httpx.AsyncClient() as client:
        with open("my_voice.wav", "rb") as f:
            resp = await client.post(f"{BASE_URL}/voices/clone", files={
                "audio": ("my_voice.wav", f, "audio/wav"),
            }, data={
                "name": "my_voice",
                "language": "hi",
            }, timeout=60)
        print(f"Cloned: {resp.json()}")


# --- Example 4: Hinglish Code-Mixed ---
async def hinglish_tts():
    """Generate Hinglish (Hindi-English mix) speech."""
    async with httpx.AsyncClient() as client:
        resp = await client.post(f"{BASE_URL}/synthesize", json={
            "text": "Meeting ke baad coffee chalein? Project ka deadline kal hai.",
            "language": "hi-en",
            "emotion": "neutral",
            "humanize": True,
            "humanize_level": "moderate",
        }, timeout=30)
        with open("output_hinglish.wav", "wb") as f:
            f.write(resp.content)
        print("Saved: output_hinglish.wav")


# --- Example 5: OpenAI-Compatible Endpoint ---
async def openai_compatible():
    """Use the OpenAI-compatible TTS endpoint."""
    async with httpx.AsyncClient() as client:
        resp = await client.post(f"{BASE_URL}/v1/audio/speech", json={
            "model": "voiceforge",
            "input": "Hello, this is VoiceForge speaking!",
            "voice": "default",
        }, timeout=30)
        with open("output_openai.wav", "wb") as f:
            f.write(resp.content)
        print("Saved: output_openai.wav")


# --- Example 6: Streaming via WebSocket ---
async def stream_speech():
    """Stream speech via WebSocket."""
    import websockets
    async with websockets.connect(f"ws://localhost:8000/ws/stream") as ws:
        await ws.send('{"text": "Yeh streaming test hai", "language": "hi-en"}')
        chunks = []
        while True:
            try:
                chunk = await asyncio.wait_for(ws.recv(), timeout=10)
                if isinstance(chunk, bytes):
                    chunks.append(chunk)
            except asyncio.TimeoutError:
                break
        with open("output_stream.wav", "wb") as f:
            f.write(b"".join(chunks))
        print(f"Streamed: {len(chunks)} chunks -> output_stream.wav")


# --- Example 7: Check Engine Status ---
async def check_engines():
    """Check which engines are available."""
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{BASE_URL}/engines")
        print("Available engines:")
        for name, info in resp.json().items():
            status = "READY" if info["initialized"] else "OFF"
            print(f"  {name}: {status} (priority: {info['priority']})")


if __name__ == "__main__":
    print("=== VoiceForge Usage Examples ===\n")
    print("Make sure server is running: voiceforge server\n")
    asyncio.run(check_engines())
    asyncio.run(hindi_tts())
    asyncio.run(hinglish_tts())
    asyncio.run(openai_compatible())
    print("\nDone! Check the .wav files.")
