"""
Text Preprocessor - Make text ready for natural-sounding speech.

Handles: breathing marks, micro-pauses, filler words, number/abbreviation
expansion, and speaking style adaptation for Hindi/English/Hinglish.
"""

import re
import random
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .types import Language, Emotion

logger = logging.getLogger(__name__)


class SpeakingStyle(str, Enum):
    CONVERSATIONAL = "conversational"
    NARRATION = "narration"
    PRESENTATION = "presentation"
    EMOTIONAL = "emotional"
    STORYTELLING = "storytelling"


@dataclass
class PreprocessConfig:
    style: SpeakingStyle = SpeakingStyle.CONVERSATIONAL
    add_breathing: bool = True
    add_micro_pauses: bool = True
    add_fillers: bool = False
    filler_frequency: float = 0.15
    add_emphasis: bool = True
    normalize_numbers: bool = True
    normalize_abbreviations: bool = True
    max_sentence_length: int = 100
    breathing_interval: int = 12


BREATH_MARK = "..."
LONG_BREATH = "...... "
MICRO_PAUSE = ", "
DRAMATIC_PAUSE = "... ... "

HINDI_FILLERS = ["toh", "matlab", "aur", "haan", "dekho", "suno", "bas", "waise"]
ENGLISH_FILLERS = ["so", "well", "you know", "like", "basically", "actually"]
HINGLISH_FILLERS = ["toh basically", "matlab like", "so haan", "aur you know"]


class TextPreprocessor:
    """Preprocesses text to make TTS output sound natural and human-like."""

    def __init__(self, config: Optional[PreprocessConfig] = None):
        self.config = config or PreprocessConfig()

    def process(self, text: str, language: Language = Language.HINDI,
                emotion: Emotion = Emotion.NEUTRAL, style: Optional[SpeakingStyle] = None) -> str:
        if style:
            self.config.style = style
            self._apply_style_defaults()

        text = self._clean_text(text)
        if self.config.normalize_numbers:
            text = self._normalize_numbers(text, language)
        if self.config.normalize_abbreviations:
            text = self._normalize_abbreviations(text, language)

        segments = self._split_into_breath_groups(text)

        if self.config.add_breathing:
            segments = self._add_breathing_marks(segments, emotion)
        if self.config.add_micro_pauses:
            segments = [self._add_micro_pauses(s) for s in segments]
        if self.config.add_fillers:
            segments = self._add_filler_words(segments, language)

        result = " ".join(segments)
        result = self._final_cleanup(result)
        return result

    def _clean_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text.strip())
        text = re.sub(r'[^\w\s।,.!?;:\-\'\"()\u0900-\u097F]', '', text)
        return text

    def _normalize_numbers(self, text: str, language: Language) -> str:
        hindi_nums = {
            '0': 'shunya', '1': 'ek', '2': 'do', '3': 'teen', '4': 'chaar',
            '5': 'paanch', '6': 'chhah', '7': 'saat', '8': 'aath', '9': 'nau',
            '10': 'das', '20': 'bees', '50': 'pachaas', '100': 'ek sau',
            '1000': 'ek hazaar', '100000': 'ek lakh', '10000000': 'ek crore',
        }
        def replace_number(match):
            num = match.group(0)
            return hindi_nums.get(num, num)
        if language in (Language.HINDI, Language.HINGLISH):
            return re.sub(r'\b\d+\b', replace_number, text)
        return text

    def _normalize_abbreviations(self, text: str, language: Language) -> str:
        abbrevs = {
            r'\bDr\.?\b': 'Doctor', r'\bMr\.?\b': 'Mister', r'\bMrs\.?\b': 'Misses',
            r'\bProf\.?\b': 'Professor', r'\betc\.?\b': 'etcetera', r'\bRs\.?\b': 'rupaye',
            r'\bkg\b': 'kilogram', r'\bkm\b': 'kilometer',
        }
        for pattern, replacement in abbrevs.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    def _split_into_breath_groups(self, text: str) -> list[str]:
        sentences = re.split(r'([।.!?]+)', text)
        combined = []
        for i in range(0, len(sentences) - 1, 2):
            sent = sentences[i].strip()
            punct = sentences[i + 1] if i + 1 < len(sentences) else ""
            if sent:
                combined.append(sent + punct)
        if len(sentences) % 2 == 1 and sentences[-1].strip():
            combined.append(sentences[-1].strip())

        result = []
        for segment in combined:
            words = segment.split()
            if len(words) > self.config.breathing_interval:
                result.extend(self._split_at_natural_breaks(segment))
            else:
                result.append(segment)
        return result

    def _split_at_natural_breaks(self, text: str) -> list[str]:
        break_pattern = r'(,\s*|\s+(?:aur|lekin|par|toh|ki|phir|and|but|or|so|then)\s+)'
        parts = re.split(break_pattern, text)
        segments = []
        current = ""
        for part in parts:
            current += part
            if len(current.split()) >= self.config.breathing_interval // 2:
                segments.append(current.strip())
                current = ""
        if current.strip():
            segments.append(current.strip())
        return segments if segments else [text]

    def _add_breathing_marks(self, segments: list[str], emotion: Emotion) -> list[str]:
        if len(segments) <= 1:
            return segments
        breath_styles = {
            Emotion.NEUTRAL: BREATH_MARK, Emotion.HAPPY: BREATH_MARK,
            Emotion.SAD: LONG_BREATH, Emotion.ANGRY: MICRO_PAUSE,
            Emotion.EXCITED: MICRO_PAUSE, Emotion.CALM: LONG_BREATH,
            Emotion.SURPRISED: DRAMATIC_PAUSE, Emotion.WHISPER: LONG_BREATH,
            Emotion.SARCASTIC: BREATH_MARK,
        }
        breath = breath_styles.get(emotion, BREATH_MARK)
        result = [segments[0]]
        for segment in segments[1:]:
            result.append(breath + segment)
        return result

    def _add_micro_pauses(self, text: str) -> str:
        text = re.sub(r',\s*', ', ', text)
        text = re.sub(r'\s*[-–—]\s*', '... ', text)
        text = re.sub(r';\s*', '... ', text)
        return text

    def _add_filler_words(self, segments: list[str], language: Language) -> list[str]:
        if self.config.style not in (SpeakingStyle.CONVERSATIONAL, SpeakingStyle.STORYTELLING):
            return segments
        fillers = {Language.HINDI: HINDI_FILLERS, Language.ENGLISH: ENGLISH_FILLERS, Language.HINGLISH: HINGLISH_FILLERS}
        filler_list = fillers.get(language, HINDI_FILLERS)
        result = []
        for i, segment in enumerate(segments):
            if i > 0 and random.random() < self.config.filler_frequency:
                filler = random.choice(filler_list)
                segment = f"{filler}... {segment}"
            result.append(segment)
        return result

    def _final_cleanup(self, text: str) -> str:
        text = re.sub(r'(\.{3,}\s*){2,}', '... ', text)
        text = re.sub(r'\s{2,}', ' ', text)
        text = text.strip()
        if text and text[-1] not in '.!?।':
            text += '.'
        return text

    def _apply_style_defaults(self) -> None:
        style = self.config.style
        if style == SpeakingStyle.CONVERSATIONAL:
            self.config.add_breathing = True
            self.config.add_fillers = True
            self.config.filler_frequency = 0.15
            self.config.breathing_interval = 10
        elif style == SpeakingStyle.NARRATION:
            self.config.add_breathing = True
            self.config.add_fillers = False
            self.config.breathing_interval = 15
        elif style == SpeakingStyle.PRESENTATION:
            self.config.add_breathing = True
            self.config.add_fillers = False
            self.config.breathing_interval = 12
        elif style == SpeakingStyle.EMOTIONAL:
            self.config.add_breathing = True
            self.config.add_fillers = False
            self.config.breathing_interval = 8
        elif style == SpeakingStyle.STORYTELLING:
            self.config.add_breathing = True
            self.config.add_fillers = True
            self.config.filler_frequency = 0.10
            self.config.breathing_interval = 10
