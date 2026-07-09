from faster_whisper import WhisperModel
import re

model = WhisperModel("medium", device="cpu", compute_type="int8")


def normalize_lang(lang):
    lang = (lang or "").strip().lower()

    if lang in ["ml", "ml-in", "malayalam"]:
        return "ml"
    if lang in ["en", "en-in", "english"]:
        return "en"

    return None


def is_hallucinated(text):
    if not text or len(text.strip()) < 2:
        return True
    # detect repeated character spam like മമമമമമ
    cleaned = text.strip()
    if len(set(cleaned.replace(" ", ""))) <= 2:
        return True
    # detect if same word repeats more than 5 times
    words = cleaned.split()
    if len(words) > 8 and len(set(words)) <= 1:
        return True
    return False


def transcribe_audio(audio_path, lang=None):
    normalized_lang = normalize_lang(lang)

    kwargs = {
        "beam_size": 7,
        "best_of": 5,
        "vad_filter": True,
        "temperature": 0.0,
        "condition_on_previous_text": False,
    }

    if normalized_lang == "ml":
        kwargs["language"] = "ml"          # force Malayalam
        kwargs["task"] = "transcribe"      # transcribe, NOT translate
        kwargs["beam_size"] = 10           # more beams = better accuracy
        kwargs["best_of"] = 7
    elif normalized_lang:
        kwargs["language"] = normalized_lang

    segments, info = model.transcribe(audio_path, **kwargs)

    text = " ".join(segment.text for segment in segments).strip()
    detected_language = info.language or normalized_lang or "en"

    if is_hallucinated(text):
        return "", normalized_lang or "en"

    return text, detected_language