"""
Prosody Controller - Natural Hindi/English/Hinglish Speech Rhythm.

Handles stress patterns, question intonation, code-switch pauses,
emphasis words, and natural Hindi speech rhythm.
"""

import re
import logging
from dataclasses import dataclass
from typing import Optional

from .types import Language, Emotion

logger = logging.getLogger(__name__)

HINDI_EMPHASIS_WORDS = {
    "bahut", "bahot", "ekdum", "bilkul", "sachchi", "sach",
    "pakka", "zaroor", "zarur", "hamesha", "kabhi",
    "kya", "waah", "arre", "oho", "arey", "haan",
    "nahi", "nah", "mat", "ruk", "chal", "bas", "sabse",
}

HINDI_QUESTION_WORDS = {
    "kya", "kaise", "kahan", "kahaan", "kyun", "kyunki",
    "kab", "kaun", "kitna", "kitne", "kitni", "kidhar",
    "kaisa", "kaisi", "kon", "kiske", "kiski",
}

COMMON_ENGLISH_IN_HINGLISH = {
    "meeting", "office", "call", "email", "project", "deadline",
    "presentation", "report", "team", "update", "schedule",
    "please", "sorry", "thanks", "okay", "actually", "basically",
    "problem", "solution", "coffee", "lunch", "dinner",
    "phone", "message", "laptop", "computer", "internet",
}

HINDI_PAUSE_WORDS = {
    "ke", "ki", "ka", "ko", "mein", "se", "par", "pe",
    "aur", "lekin", "par", "magar", "phir", "toh",
    "isliye", "kyunki", "jab", "tab",
}


@dataclass
class ProsodyMarkers:
    text: str
    emphasis_positions: list[int]
    pause_positions: list[int]
    question_segments: list[tuple]
    code_switch_points: list[int]
    slow_down_regions: list[tuple]


class ProsodyController:
    def analyze(self, text: str, language: Language) -> ProsodyMarkers:
        words = text.split()
        markers = ProsodyMarkers(
            text=text, emphasis_positions=[], pause_positions=[],
            question_segments=[], code_switch_points=[], slow_down_regions=[],
        )
        if not words:
            return markers

        markers.emphasis_positions = self._find_emphasis_words(words, language)
        markers.pause_positions = self._find_pause_points(words, language)
        markers.question_segments = self._find_questions(text, words, language)
        if language in (Language.HINGLISH, Language.HINDI):
            markers.code_switch_points = self._find_code_switches(words)
        markers.slow_down_regions = self._find_slowdown_regions(words)
        return markers

    def apply_markers(self, text: str, markers: ProsodyMarkers) -> str:
        words = text.split()
        for idx in sorted(markers.code_switch_points, reverse=True):
            if idx < len(words):
                words[idx] = "... " + words[idx]
        for idx in sorted(markers.pause_positions, reverse=True):
            if idx < len(words):
                words[idx] = words[idx] + ","
        for start, end in markers.slow_down_regions:
            if start < len(words):
                words[start] = "... " + words[start]
        result = " ".join(words)
        result = re.sub(r',\s*,', ',', result)
        result = re.sub(r'\.\.\.\s*\.\.\.', '...', result)
        result = re.sub(r'\s{2,}', ' ', result)
        return result

    def _find_emphasis_words(self, words, language):
        positions = []
        for i, word in enumerate(words):
            clean = re.sub(r'[^\w]', '', word.lower())
            if clean in HINDI_EMPHASIS_WORDS:
                positions.append(i)
            if word.isupper() and len(word) > 1:
                positions.append(i)
        return positions

    def _find_pause_points(self, words, language):
        positions = []
        for i, word in enumerate(words):
            clean = re.sub(r'[^\w]', '', word.lower())
            if clean in HINDI_PAUSE_WORDS and i > 0:
                positions.append(i)
            if clean in ("aur", "and", "lekin", "but") and i > 0:
                positions.append(i - 1)
        return positions

    def _find_questions(self, text, words, language):
        segments = []
        if "?" in text:
            sentences = re.split(r'[।.!]+', text)
            char_pos = 0
            for sent in sentences:
                if "?" in sent:
                    word_start = len(text[:char_pos].split())
                    word_end = word_start + len(sent.split())
                    segments.append((word_start, word_end))
                char_pos += len(sent) + 1
        if words:
            first_word = re.sub(r'[^\w]', '', words[0].lower())
            if first_word in HINDI_QUESTION_WORDS:
                segments.append((0, len(words)))
        return segments

    def _find_code_switches(self, words):
        points = []
        prev_is_english = None
        for i, word in enumerate(words):
            clean = re.sub(r'[^\w]', '', word.lower())
            is_english = clean in COMMON_ENGLISH_IN_HINGLISH or self._looks_english(clean)
            if prev_is_english is not None and is_english != prev_is_english:
                points.append(i)
            prev_is_english = is_english
        return points

    def _find_slowdown_regions(self, words):
        regions = []
        for i, word in enumerate(words):
            if re.match(r'\d+', word):
                regions.append((i, i + 1))
            elif word[0].isupper() and len(word) > 2 and i > 0:
                regions.append((i, i + 1))
        return regions

    @staticmethod
    def _looks_english(word):
        if not word:
            return False
        return all(c.isascii() and c.isalpha() for c in word) and len(word) > 2
