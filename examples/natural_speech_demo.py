"""
VoiceForge - Natural Speech Pipeline Demo
Shows how the humanizer pipeline processes text and audio.
Run: python examples/natural_speech_demo.py
"""

from voiceforge.core.text_preprocessor import TextPreprocessor, PreprocessConfig, SpeakingStyle
from voiceforge.core.prosody import ProsodyController
from voiceforge.core.humanizer import AudioHumanizer, HumanizeLevel
from voiceforge.core.types import Language


def demo_preprocessing():
    """Show text preprocessing for different speaking styles."""
    text = "Aaj meeting mein bahut important baat hui. Rs. 500 ka budget approve hua. Dr. Sharma ne kaha ki deadline 15 March hai."

    print("=" * 60)
    print("TEXT PREPROCESSING DEMO")
    print("=" * 60)
    print(f"\nOriginal: {text}\n")

    styles = [SpeakingStyle.CONVERSATIONAL, SpeakingStyle.NARRATION,
              SpeakingStyle.PRESENTATION, SpeakingStyle.STORYTELLING]

    for style in styles:
        preprocessor = TextPreprocessor(PreprocessConfig(style=style))
        result = preprocessor.process(text=text, language=Language.HINGLISH, emotion="neutral")
        print(f"[{style.value}]:")
        print(f"  {result}\n")


def demo_prosody():
    """Show prosody analysis for Hindi/Hinglish text."""
    texts = [
        ("Kya tumne meeting ka email dekha?", Language.HINGLISH),
        ("Bahut achha kaam kiya tumne, ekdum perfect!", Language.HINDI),
        ("Office mein aaj bahut kaam tha lekin coffee break mast tha", Language.HINGLISH),
    ]

    print("=" * 60)
    print("PROSODY ANALYSIS DEMO")
    print("=" * 60)

    prosody = ProsodyController()
    for text, lang in texts:
        markers = prosody.analyze(text, lang)
        result = prosody.apply_markers(text, markers)
        print(f"\nOriginal:  {text}")
        print(f"Language:  {lang.value}")
        print(f"Emphasis:  {markers.emphasis_positions}")
        print(f"Pauses:    {markers.pause_positions}")
        print(f"Questions: {markers.question_segments}")
        print(f"CodeSwitch:{markers.code_switch_points}")
        print(f"Result:    {result}")


def demo_humanizer_levels():
    """Show humanizer configuration at different levels."""
    print("\n" + "=" * 60)
    print("HUMANIZER LEVELS")
    print("=" * 60)

    for level in HumanizeLevel:
        h = AudioHumanizer(level)
        print(f"\n[{level.value}]:")
        print(f"  Pitch variation:  {h.config.pitch_variation_cents} cents")
        print(f"  Speed variation:  {h.config.speed_variation_amount*100:.0f}%")
        print(f"  Breathing volume: {h.config.breathing_volume:.1f}")
        print(f"  Room size:        {h.config.room_size*100:.0f}%")
        print(f"  Vocal fry:        {h.config.vocal_fry_amount*100:.0f}%")
        print(f"  Warmth boost:     {h.config.warmth_boost_db:.1f} dB")


if __name__ == "__main__":
    demo_preprocessing()
    demo_prosody()
    demo_humanizer_levels()
    print("\n" + "=" * 60)
    print("Pipeline: Text Preprocess -> Prosody -> TTS Engine -> Humanizer")
    print("=" * 60)
