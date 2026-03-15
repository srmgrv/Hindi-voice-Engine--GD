"""Voice Manager - Manage cloned and saved voices."""

import json
import logging
import shutil
import re
from pathlib import Path
from typing import Optional

from .types import VoiceProfile, Language

logger = logging.getLogger(__name__)
DEFAULT_VOICES_DIR = Path("voices")


class VoiceManager:
    def __init__(self, voices_dir=None):
        self.voices_dir = voices_dir or DEFAULT_VOICES_DIR
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self._profiles = {}
        self._load_saved_voices()

    def _load_saved_voices(self):
        for voice_dir in self.voices_dir.iterdir():
            if voice_dir.is_dir():
                meta_file = voice_dir / "meta.json"
                if meta_file.exists():
                    try:
                        meta = json.loads(meta_file.read_text())
                        ref_audio = voice_dir / "reference.wav"
                        profile = VoiceProfile(
                            name=meta["name"],
                            reference_audio=ref_audio if ref_audio.exists() else None,
                            language=Language(meta.get("language", "hi")),
                            description=meta.get("description", ""),
                        )
                        self._profiles[profile.name] = profile
                    except Exception as e:
                        logger.warning(f"Failed to load voice {voice_dir.name}: {e}")

    def get_voice(self, name):
        return self._profiles.get(name)

    def list_voices(self):
        return list(self._profiles.values())

    def save_voice(self, profile):
        voice_dir = self.voices_dir / re.sub(r'[^\w\-]', '_', profile.name.lower().strip())
        voice_dir.mkdir(parents=True, exist_ok=True)
        if profile.reference_audio and profile.reference_audio.exists():
            ref_dest = voice_dir / "reference.wav"
            if profile.reference_audio != ref_dest:
                shutil.copy2(profile.reference_audio, ref_dest)
            profile.reference_audio = ref_dest
        meta = {"name": profile.name, "language": profile.language.value, "description": profile.description}
        (voice_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        self._profiles[profile.name] = profile
        return voice_dir

    def delete_voice(self, name):
        if name not in self._profiles:
            return False
        voice_dir = self.voices_dir / re.sub(r'[^\w\-]', '_', name.lower().strip())
        if voice_dir.exists():
            shutil.rmtree(voice_dir)
        del self._profiles[name]
        return True

    def validate_reference_audio(self, audio_path):
        if not audio_path.exists():
            return {"valid": False, "error": "File not found"}
        try:
            import wave
            with wave.open(str(audio_path), 'rb') as wf:
                duration = wf.getnframes() / wf.getframerate()
                sample_rate = wf.getframerate()
                channels = wf.getnchannels()
            warnings = []
            if duration < 3:
                warnings.append("Audio too short (<3s). Aim for 5-30 seconds.")
            elif duration > 60:
                warnings.append("Audio too long (>60s). First 30s will be used.")
            if sample_rate < 16000:
                warnings.append(f"Low sample rate ({sample_rate}Hz). 16kHz+ recommended.")
            return {"valid": True, "duration_seconds": round(duration, 2),
                    "sample_rate": sample_rate, "channels": channels, "warnings": warnings}
        except Exception:
            return {"valid": False, "error": "Unsupported audio format. Use WAV, MP3, or FLAC."}
