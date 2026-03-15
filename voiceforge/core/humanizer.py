"""
Audio Humanizer - Post-process TTS audio to sound naturally human.

Applies: pitch micro-variation, breathing sounds, room ambience,
speed variation, vocal fry, volume dynamics, warmth EQ, micro noise.

Pipeline:
  Raw TTS Audio -> Pitch Variation -> Breathing -> Speed Variation
  -> Volume Dynamics -> Warmth EQ -> Room Ambience -> Final Mix
"""

import io
import wave
import math
import random
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class HumanizeLevel(str, Enum):
    SUBTLE = "subtle"
    MODERATE = "moderate"
    EXPRESSIVE = "expressive"


@dataclass
class HumanizeConfig:
    level: HumanizeLevel = HumanizeLevel.MODERATE
    sample_rate: int = 24000
    pitch_variation: bool = True
    pitch_variation_cents: float = 15.0
    pitch_drift_hz: float = 0.5
    add_breathing: bool = True
    breath_volume: float = 0.03
    breath_duration_ms: int = 250
    speed_variation: bool = True
    speed_variation_amount: float = 0.05
    volume_dynamics: bool = True
    volume_variation_db: float = 2.0
    add_warmth: bool = True
    warmth_amount: float = 0.3
    add_room_ambience: bool = True
    room_size: float = 0.15
    room_dampening: float = 0.7
    add_vocal_fry: bool = True
    vocal_fry_amount: float = 0.2
    add_micro_noise: bool = True
    micro_noise_amount: float = 0.002


PRESETS = {
    HumanizeLevel.SUBTLE: HumanizeConfig(
        level=HumanizeLevel.SUBTLE, pitch_variation_cents=8.0,
        breath_volume=0.015, speed_variation_amount=0.02,
        volume_variation_db=1.0, warmth_amount=0.15,
        room_size=0.08, vocal_fry_amount=0.1, micro_noise_amount=0.001,
    ),
    HumanizeLevel.MODERATE: HumanizeConfig(level=HumanizeLevel.MODERATE),
    HumanizeLevel.EXPRESSIVE: HumanizeConfig(
        level=HumanizeLevel.EXPRESSIVE, pitch_variation_cents=25.0,
        breath_volume=0.05, speed_variation_amount=0.08,
        volume_variation_db=3.5, warmth_amount=0.5,
        room_size=0.22, vocal_fry_amount=0.35, micro_noise_amount=0.003,
    ),
}


class AudioHumanizer:
    def __init__(self, level: HumanizeLevel = HumanizeLevel.MODERATE):
        self.config = PRESETS.get(level, PRESETS[HumanizeLevel.MODERATE])

    def process(self, audio: np.ndarray, sample_rate: int = 24000) -> np.ndarray:
        self.config.sample_rate = sample_rate
        audio = audio.astype(np.float32).flatten()
        if len(audio) == 0:
            return audio

        if self.config.pitch_variation:
            audio = self._apply_pitch_variation(audio)
        if self.config.speed_variation:
            audio = self._apply_speed_variation(audio)
        if self.config.volume_dynamics:
            audio = self._apply_volume_dynamics(audio)
        if self.config.add_warmth:
            audio = self._apply_warmth(audio)
        if self.config.add_vocal_fry:
            audio = self._apply_vocal_fry(audio)
        if self.config.add_micro_noise:
            audio = self._apply_micro_noise(audio)
        if self.config.add_breathing:
            audio = self._inject_breathing(audio)
        if self.config.add_room_ambience:
            audio = self._apply_room_ambience(audio)

        audio = self._normalize(audio)
        return audio

    def process_bytes(self, audio_bytes: bytes, sample_rate: int = 24000) -> bytes:
        audio_array = self._bytes_to_array(audio_bytes)
        if audio_array is None:
            return audio_bytes
        processed = self.process(audio_array, sample_rate)
        return self._array_to_bytes(processed, sample_rate)

    def _apply_pitch_variation(self, audio):
        sr = self.config.sample_rate
        n = len(audio)
        t = np.arange(n, dtype=np.float32) / sr
        drift_freq = self.config.pitch_drift_hz
        max_shift = self.config.pitch_variation_cents / 1200.0
        modulation = (
            0.6 * np.sin(2 * np.pi * drift_freq * t) +
            0.3 * np.sin(2 * np.pi * drift_freq * 1.7 * t + 0.5) +
            0.1 * np.sin(2 * np.pi * drift_freq * 3.1 * t + 1.2)
        )
        phase_mod = max_shift * np.cumsum(modulation) / sr
        indices = np.arange(n) + phase_mod * sr
        indices = np.clip(indices, 0, n - 1).astype(np.int32)
        return audio[indices]

    def _apply_speed_variation(self, audio):
        sr = self.config.sample_rate
        n = len(audio)
        amount = self.config.speed_variation_amount
        t = np.linspace(0, 1, n)
        speed_curve = 1.0 + amount * np.sin(2 * np.pi * 0.3 * t * (n / sr))
        end_region = int(n * 0.05)
        if end_region > 0:
            slowdown = np.linspace(1.0, 1.0 - amount * 2, end_region)
            speed_curve[-end_region:] *= slowdown
        cumulative = np.cumsum(speed_curve)
        cumulative = cumulative / cumulative[-1] * (n - 1)
        indices = np.clip(cumulative.astype(np.int32), 0, n - 1)
        return audio[indices]

    def _apply_volume_dynamics(self, audio):
        n = len(audio)
        sr = self.config.sample_rate
        db_range = self.config.volume_variation_db
        t = np.arange(n, dtype=np.float32) / sr
        envelope = (
            0.5 * np.sin(2 * np.pi * 0.4 * t) +
            0.3 * np.sin(2 * np.pi * 0.9 * t + 0.7) +
            0.2 * np.sin(2 * np.pi * 1.6 * t + 1.3)
        )
        gain_db = envelope * db_range
        gain_linear = 10 ** (gain_db / 20.0)
        return audio * gain_linear.astype(np.float32)

    def _apply_warmth(self, audio):
        amount = self.config.warmth_amount
        sr = self.config.sample_rate
        alpha = min(300.0 / (sr / 2), 0.99)
        low_passed = np.zeros_like(audio)
        low_passed[0] = audio[0]
        for i in range(1, len(audio)):
            low_passed[i] = alpha * audio[i] + (1 - alpha) * low_passed[i-1]
        return audio + amount * low_passed

    def _apply_vocal_fry(self, audio):
        n = len(audio)
        amount = self.config.vocal_fry_amount
        fry_region = int(n * 0.08)
        if fry_region < 100:
            return audio
        fry_freq = random.uniform(40, 80)
        t = np.arange(fry_region, dtype=np.float32) / self.config.sample_rate
        creak = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * fry_freq * t))
        fade_in = np.linspace(0, 1, fry_region) ** 2
        fry_mask = 1.0 - amount * fade_in * (1.0 - creak)
        audio[-fry_region:] = audio[-fry_region:] * fry_mask.astype(np.float32)
        return audio

    def _apply_micro_noise(self, audio):
        amount = self.config.micro_noise_amount
        n = len(audio)
        white = np.random.randn(n).astype(np.float32)
        pink = np.zeros_like(white)
        pink[0] = white[0]
        for i in range(1, n):
            pink[i] = 0.95 * pink[i-1] + white[i]
        pink = pink / (np.max(np.abs(pink)) + 1e-8)
        speech_energy = np.convolve(np.abs(audio), np.ones(int(self.config.sample_rate * 0.02)), mode='same')
        gate = (speech_energy > 0.01).astype(np.float32)
        return audio + amount * pink * gate

    def _inject_breathing(self, audio):
        sr = self.config.sample_rate
        n = len(audio)
        frame_size = int(sr * 0.03)
        energy = np.array([
            np.mean(np.abs(audio[i:i+frame_size]))
            for i in range(0, n - frame_size, frame_size)
        ])
        silence_threshold = np.percentile(energy, 15)
        is_silence = energy < max(silence_threshold, 0.005)
        min_silence_frames = int(0.1 * sr / frame_size)
        silence_starts = []
        count = 0
        for i, silent in enumerate(is_silence):
            if silent:
                count += 1
            else:
                if count >= min_silence_frames:
                    start = (i - count) * frame_size
                    silence_starts.append(start)
                count = 0
        result = audio.copy()
        for start in silence_starts:
            breath = self._generate_breath_sound(sr)
            end = start + len(breath)
            if end <= n:
                result[start:end] += breath * self.config.breath_volume
        return result

    def _generate_breath_sound(self, sr):
        duration = self.config.breath_duration_ms / 1000.0
        n = int(sr * duration)
        noise = np.random.randn(n).astype(np.float32)
        alpha_lp = min(2000.0 / (sr / 2), 0.99)
        filtered = np.zeros_like(noise)
        filtered[0] = noise[0]
        for i in range(1, n):
            filtered[i] = alpha_lp * noise[i] + (1 - alpha_lp) * filtered[i-1]
        alpha_hp = min(200.0 / (sr / 2), 0.99)
        low = np.zeros_like(filtered)
        low[0] = filtered[0]
        for i in range(1, n):
            low[i] = alpha_hp * filtered[i] + (1 - alpha_hp) * low[i-1]
        breath = filtered - low
        attack = int(n * 0.15)
        release = int(n * 0.85)
        envelope = np.ones(n)
        envelope[:attack] = np.linspace(0, 1, attack) ** 0.5
        envelope[-release:] = np.linspace(1, 0, release) ** 2
        return breath * envelope

    def _apply_room_ambience(self, audio):
        size = self.config.room_size
        damp = self.config.room_dampening
        sr = self.config.sample_rate
        if size < 0.01:
            return audio
        base_delay = int(sr * 0.02 * size)
        delays = [base_delay, int(base_delay * 1.31), int(base_delay * 1.69), int(base_delay * 2.13)]
        feedback = 0.3 * size
        n = len(audio)
        reverb = np.zeros(n + max(delays) * 4, dtype=np.float32)
        reverb[:n] = audio
        for delay in delays:
            for i in range(delay, len(reverb)):
                reverb[i] += feedback * reverb[i - delay]
            feedback *= damp
        reverb = reverb[:n]
        wet_amount = size * 0.5
        return (1 - wet_amount) * audio + wet_amount * reverb

    def _normalize(self, audio, target_db=-3.0):
        peak = np.max(np.abs(audio))
        if peak < 1e-8:
            return audio
        target_linear = 10 ** (target_db / 20.0)
        return audio * (target_linear / peak)

    def _bytes_to_array(self, audio_bytes):
        try:
            buffer = io.BytesIO(audio_bytes)
            with wave.open(buffer, 'rb') as wf:
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
                sample_width = wf.getsampwidth()
                if sample_width == 2:
                    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
                elif sample_width == 4:
                    data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483647.0
                else:
                    data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
                return data
        except Exception as e:
            logger.warning(f"Failed to decode WAV bytes: {e}")
            return None

    def _array_to_bytes(self, audio, sample_rate):
        buffer = io.BytesIO()
        audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(buffer, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_int16.tobytes())
        buffer.seek(0)
        return buffer.read()


def humanize_audio(audio_bytes, level=HumanizeLevel.MODERATE, sample_rate=24000):
    """Quick function to humanize TTS audio."""
    humanizer = AudioHumanizer(level)
    return humanizer.process_bytes(audio_bytes, sample_rate)
