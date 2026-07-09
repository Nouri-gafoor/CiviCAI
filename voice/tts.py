import edge_tts


def normalize_lang(lang):
    lang = (lang or "").strip().lower()

    if lang in ["ml", "ml-in", "malayalam"]:
        return "ml"
    if lang in ["en", "en-in", "english"]:
        return "en"

    return "en"


async def generate_tts(text, output_file, lang="en"):
    lang = normalize_lang(lang)

    primary_voice = "ml-IN-MidhunNeural" if lang == "ml" else "en-IN-PrabhatNeural"
    fallback_voice = "ml-IN-SobhanaNeural" if lang == "ml" else "en-IN-PrabhatNeural"

    try:
        communicate = edge_tts.Communicate(text, primary_voice)
        await communicate.save(output_file)
    except Exception:
        try:
            communicate = edge_tts.Communicate(text, fallback_voice)
            await communicate.save(output_file)
        except Exception:
            communicate = edge_tts.Communicate(text, "en-IN-PrabhatNeural")
            await communicate.save(output_file)