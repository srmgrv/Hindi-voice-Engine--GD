"""VoiceForge CLI"""

import argparse
import asyncio
import sys
import logging
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="voiceforge", description="VoiceForge - Local Hindi Voice Engine")
    parser.add_argument("--verbose", "-v", action="store_true")
    subparsers = parser.add_subparsers(dest="command")

    speak_p = subparsers.add_parser("speak", help="Generate speech")
    speak_p.add_argument("text")
    speak_p.add_argument("--voice", "-V")
    speak_p.add_argument("--language", "-l", default="hi", choices=["hi", "en", "hi-en"])
    speak_p.add_argument("--emotion", "-e", default="neutral",
                        choices=["neutral","happy","sad","angry","excited","calm","surprised","whisper","sarcastic"])
    speak_p.add_argument("--intensity", "-i", type=float, default=0.5)
    speak_p.add_argument("--speed", "-s", type=float, default=1.0)
    speak_p.add_argument("--engine", choices=["chatterbox","xtts_v2","mlx_audio","indic_f5"])
    speak_p.add_argument("--output", "-o", default="output.wav")
    speak_p.add_argument("--play", "-p", action="store_true")
    speak_p.add_argument("--format", "-f", default="wav", choices=["wav","mp3","flac"])

    clone_p = subparsers.add_parser("clone", help="Clone a voice")
    clone_p.add_argument("name")
    clone_p.add_argument("audio")
    clone_p.add_argument("--language", "-l", default="hi", choices=["hi","en","hi-en"])
    clone_p.add_argument("--description", "-d", default="")
    clone_p.add_argument("--engine", choices=["chatterbox","xtts_v2","mlx_audio","indic_f5"])

    server_p = subparsers.add_parser("server", help="Start API server")
    server_p.add_argument("--host", default="0.0.0.0")
    server_p.add_argument("--port", "-p", type=int, default=8000)
    server_p.add_argument("--reload", action="store_true")

    subparsers.add_parser("voices", help="List voices")
    subparsers.add_parser("engines", help="List engines")

    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    if args.command == "speak":
        asyncio.run(_cmd_speak(args))
    elif args.command == "clone":
        asyncio.run(_cmd_clone(args))
    elif args.command == "server":
        _cmd_server(args)
    elif args.command == "voices":
        _cmd_voices()
    elif args.command == "engines":
        asyncio.run(_cmd_engines())
    else:
        parser.print_help()


async def _cmd_speak(args):
    from .core.engine_manager import EngineManager
    from .core.voice_manager import VoiceManager
    from .core.types import TTSRequest, Language, Emotion, AudioFormat, EngineType
    print(f"Generating: \"{args.text[:50]}{'...' if len(args.text)>50 else ''}\"")
    manager = EngineManager()
    vm = VoiceManager()
    await _register_engines(manager)
    if not manager.available_engines:
        print("No engines available! Install: pip install chatterbox-tts")
        sys.exit(1)
    voice = vm.get_voice(args.voice) if args.voice else None
    request = TTSRequest(text=args.text, voice=voice, language=Language(args.language),
                        emotion=Emotion(args.emotion), emotion_intensity=args.intensity,
                        speed=args.speed, engine=EngineType(args.engine) if args.engine else None,
                        format=AudioFormat(args.format))
    response = await manager.synthesize(request)
    Path(args.output).write_bytes(response.audio_data)
    print(f"Saved: {args.output} | Engine: {response.engine_used} | Duration: {response.duration_seconds:.2f}s")
    if args.play:
        try:
            import subprocess
            if sys.platform == "darwin":
                subprocess.run(["afplay", args.output])
            elif sys.platform == "linux":
                subprocess.run(["aplay", args.output])
        except Exception as e:
            print(f"Could not play: {e}")
    await manager.shutdown()


async def _cmd_clone(args):
    from .core.engine_manager import EngineManager
    from .core.voice_manager import VoiceManager
    from .core.types import VoiceCloneRequest, Language, EngineType
    manager = EngineManager()
    vm = VoiceManager()
    await _register_engines(manager)
    audio_path = Path(args.audio)
    validation = vm.validate_reference_audio(audio_path)
    if not validation["valid"]:
        print(f"Invalid audio: {validation['error']}")
        sys.exit(1)
    request = VoiceCloneRequest(name=args.name, reference_audio_paths=[audio_path],
                               language=Language(args.language), description=args.description)
    engine_type = EngineType(args.engine) if args.engine else None
    profile = await manager.clone_voice(request, engine_type)
    vm.save_voice(profile)
    print(f"Voice '{args.name}' cloned and saved!")
    await manager.shutdown()


def _cmd_server(args):
    import uvicorn
    print(f"Starting VoiceForge on {args.host}:{args.port}")
    print(f"API Docs: http://localhost:{args.port}/docs")
    uvicorn.run("voiceforge.api.server:app", host=args.host, port=args.port, reload=args.reload)


def _cmd_voices():
    from .core.voice_manager import VoiceManager
    vm = VoiceManager()
    voices = vm.list_voices()
    if not voices:
        print("No voices. Clone one: voiceforge clone <name> <audio>")
        return
    for v in voices:
        print(f"  {v.name} ({v.language.value}) - {v.description}")


async def _cmd_engines():
    manager = EngineManager()
    await _register_engines(manager)
    for name, info in manager.engine_status.items():
        icon = "+" if info["initialized"] else "-"
        print(f"  [{icon}] {name} | stream={info['streaming']} | emotions={info['emotions']}")
    await manager.shutdown()


async def _register_engines(manager):
    engines = [
        ("chatterbox", lambda: __import__("voiceforge.engines.chatterbox_engine", fromlist=["ChatterboxEngine"]).ChatterboxEngine()),
        ("xtts_v2", lambda: __import__("voiceforge.engines.xtts_engine", fromlist=["XTTSEngine"]).XTTSEngine()),
        ("mlx_audio", lambda: __import__("voiceforge.engines.mlx_engine", fromlist=["MLXAudioEngine"]).MLXAudioEngine()),
        ("indic_f5", lambda: __import__("voiceforge.engines.indicf5_engine", fromlist=["IndicF5Engine"]).IndicF5Engine()),
    ]
    for name, create_fn in engines:
        try:
            engine = create_fn()
            manager.register_engine(engine)
            await engine.initialize()
        except Exception:
            pass

if __name__ == "__main__":
    main()
