import os

from dotenv import load_dotenv

load_dotenv(override=True)

import uuid
import io
import json
import asyncio
import re
import subprocess

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image

from rag.pdf_loader import extract_text_from_pdf
from rag.ocr_loader import extract_text_from_scanned_pdf
from rag.chunking import chunk_text
from rag.gov_classifier import classify_government_doc
from rag.embeddings import embed_texts, embedding_dim, model_name
from rag.vector_db import FaissVectorStore
from rag.gemini_pipeline import GeminiRAGPipeline

# ✅ Voice modules
from voice.stt import transcribe_audio
from voice.tts import generate_tts

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False
# ==================== ACTIVE DOCUMENT ====================
ACTIVE_DOC = None
ACTIVE_ORIGINAL = None

# ==================== PATH CONFIG ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
RAW_DIR = os.path.join(UPLOADS_DIR, "raw")
PROCESSED_DIR = os.path.join(UPLOADS_DIR, "processed")
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "vector_store")

# ✅ Where we store generated voice audio files (TTS output + mic uploads)
VOICE_DIR = os.path.join(BASE_DIR, "voice_audio")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
os.makedirs(VOICE_DIR, exist_ok=True)

# ==================== SETTINGS ====================
# ✅ You allow both PDF and images
ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg"}
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

# ==================== VECTOR STORE ====================
store = FaissVectorStore(store_dir=VECTOR_STORE_DIR, dim=embedding_dim())
print(f"✅ Vector store ready | dim={embedding_dim()} | model={model_name()}")
print(f"✅ FAISS total vectors (startup): {store.count()}")

# ==================== GEMINI PIPELINE ====================
pipeline = None
try:
    pipeline = GeminiRAGPipeline(store=store, processed_dir=PROCESSED_DIR, embed_fn=embed_texts)
    print("✅ Gemini pipeline ready")
except Exception as e:
    print("⚠️ Gemini pipeline not ready:", str(e))
    print("➡️ Set GEMINI_API_KEY and restart the app.")

# ==================== HELPERS ====================
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def is_real_pdf(file_storage) -> bool:
    head = file_storage.stream.read(5)
    file_storage.stream.seek(0)
    return head == b"%PDF-"


def is_real_image(file_storage) -> bool:
    """
    Validate that the upload is a real image.
    """
    try:
        data = file_storage.read()
        file_storage.stream.seek(0)
        img = Image.open(io.BytesIO(data))
        img.verify()  # validates header
        return img.format.lower() in {"jpeg", "jpg", "png"}
    except Exception:
        return False
    finally:
        try:
            file_storage.stream.seek(0)
        except Exception:
            pass


def safe_remove(path: str):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception:
        pass
    
def normalize_lang(lang: str) -> str:
    lang = (lang or "").strip().lower()

    if lang in ["ml", "ml-in", "malayalam"]:
        return "ml"
    if lang in ["en", "en-in", "english"]:
        return "en"

    return "en"


# ==================== PAGES ====================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/assistant")
def assistant():
    return render_template("assistant.html")


# ==================== ACTIVE DOC INFO ====================
@app.route("/active_doc", methods=["GET"])
def active_doc():
    return jsonify({
        "success": True,
        "active_stored_name": ACTIVE_DOC,
        "active_original_name": ACTIVE_ORIGINAL
    }), 200


# ==================== GEMINI TEST ROUTE ====================
@app.route("/gemini_test")
def gemini_test():
    if pipeline is None:
        return {"ok": False, "error": "Pipeline not initialized (GEMINI_API_KEY missing?)"}
    try:
        resp = pipeline.model.generate_content("Reply exactly with: GEMINI_OK")
        return {"ok": True, "response": (resp.text or "").strip()}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ==================== UPLOAD ROUTE (STRICT GOV-ONLY) ====================
@app.route("/upload", methods=["POST"])
def upload():
    global ACTIVE_DOC, ACTIVE_ORIGINAL

    if "file" not in request.files:
        return jsonify({"success": False, "message": "No file found in request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "message": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"success": False, "message": "Only PDF / JPG / PNG files are allowed"}), 400

    original_name = secure_filename(file.filename)
    ext = original_name.rsplit(".", 1)[1].lower()

    # ✅ Validate file type strongly
    if ext == "pdf" and not is_real_pdf(file):
        return jsonify({"success": False, "message": "Invalid PDF file"}), 400

    if ext in {"jpg", "jpeg", "png"} and not is_real_image(file):
        return jsonify({"success": False, "message": "Invalid image file"}), 400

    # ✅ Save RAW file
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    raw_path = os.path.join(RAW_DIR, unique_name)
    file.save(raw_path)

    # ---------------- EXTRACT TEXT ----------------
    extracted_text = ""

    try:
        if ext == "pdf":
            extracted_text = extract_text_from_pdf(raw_path) or ""

            # ✅ OCR fallback for scanned PDFs
            if len(extracted_text.strip()) < 50:
                print("⚠️ Low text in PDF → running OCR")
                ocr_text = extract_text_from_scanned_pdf(raw_path) or ""
                if ocr_text.strip():
                    extracted_text = ocr_text
        else:
            # ✅ Image OCR (use pytesseract)
            import pytesseract
            img = Image.open(raw_path).convert("RGB")
            extracted_text = pytesseract.image_to_string(img) or ""

    except Exception as e:
        print("UPLOAD EXTRACTION ERROR:", e)
        safe_remove(raw_path)
        return jsonify({"success": False, "message": f"Text extraction failed: {e}"}), 500

    extracted_ok = bool(extracted_text.strip())
    if not extracted_ok:
        safe_remove(raw_path)
        return jsonify({
            "success": False,
            "message": "❌ No text extracted. (Bad scan / OCR failed / image too unclear.)"
        }), 400

    # ✅ Save extracted text for debugging
    txt_name = unique_name.rsplit(".", 1)[0] + ".txt"
    processed_txt_path = os.path.join(PROCESSED_DIR, txt_name)
    with open(processed_txt_path, "w", encoding="utf-8") as f:
        f.write(extracted_text)

    # ---------------- GOV CHECK ----------------
    gov_result = classify_government_doc(extracted_text)

    # ✅ Strict gov-only
    if not gov_result.get("is_government_doc", False):
        safe_remove(raw_path)
        return jsonify({
            "success": False,
            "message": "❌ This does not look like an official government document. Upload only government PDFs/images.",
            "gov_confidence": gov_result.get("confidence", "low"),
            "gov_score": gov_result.get("score", 0),
            "matched_indicators": gov_result.get("matched_indicators", [])
        }), 400

    # ---------------- CHUNK + STORE ----------------
    chunks = chunk_text(extracted_text, max_chars=1200, overlap_chars=200)
    chunk_count = len(chunks)

    chunks_json_name = unique_name.rsplit(".", 1)[0] + "_chunks.json"
    chunks_json_path = os.path.join(PROCESSED_DIR, chunks_json_name)

    payload = {
        "source_file": unique_name,
        "original_name": original_name,
        "file_type": ext,
        "government_check": gov_result,
        "chunk_params": {"max_chars": 1200, "overlap_chars": 200},
        "chunk_count": chunk_count,
        "chunks": [{"chunk_id": i, "text": ch} for i, ch in enumerate(chunks)]
    }
    with open(chunks_json_path, "w", encoding="utf-8") as jf:
        json.dump(payload, jf, ensure_ascii=False, indent=2)

    vectors_added = 0
    if chunk_count > 0:
        vectors = embed_texts(chunks)
        metadatas = [{
            "stored_name": unique_name,
            "original_name": original_name,
            "chunk_id": i,
            "chunk_text": ch,
            "file_type": ext,
            "government_check": gov_result
        } for i, ch in enumerate(chunks)]

        vectors_added = store.add(vectors, metadatas)

    # ✅ Set active doc for multi-question support
    ACTIVE_DOC = unique_name
    ACTIVE_ORIGINAL = original_name

    return jsonify({
        "success": True,
        "message": "Uploaded and indexed successfully.",
        "original_name": original_name,
        "stored_name": unique_name,
        "active_doc": unique_name,
        "file_type": ext,
        "text_extracted": True,
        "chunk_count": chunk_count,
        "chunks_file": chunks_json_name,
        "gov_doc": True,
        "gov_confidence": gov_result.get("confidence", "low"),
        "gov_score": gov_result.get("score", 0),
        "vectors_added": vectors_added,
        "total_vectors": store.count()
    }), 200


# ==================== ASK ROUTE ====================
@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}

    question = (data.get("question") or "").strip()
    lang = normalize_lang(data.get("lang") or "")

    # fallback using voice detection
    if not data.get("lang") and data.get("input_type") == "voice":
        lang = "ml"   # optional (if your users mostly Malayalam)
    input_type = data.get("input_type", "text")  # ✅ NEW
    #Debugging...
    print("ASK DEBUG → lang:", lang, "| input_type:", input_type)

    if not question:
        return jsonify({"success": False, "message": "Please type a question."}), 400

    if pipeline is None:
        return jsonify({
            "success": True,
            "answer": "⚠️ Gemini is not configured. Set GEMINI_API_KEY and restart the app.",
            "sources": [],
            "audio_url": None
        }), 200

    if ACTIVE_DOC is None:
        return jsonify({
            "success": True,
            "answer": "Please upload a government PDF or image first, then ask questions.",
            "sources": [],
            "audio_url": None
        }), 200

    result = pipeline.answer(question, top_k=10, active_doc=ACTIVE_DOC, lang=lang)
    answer = result.get("answer", "Not found in the uploaded document.")

    # ✅ Clean formatting
    answer = re.sub(r"\*\*(.*?)\*\*", r"\1", answer)
    answer = re.sub(r"\*(.*?)\*", r"\1", answer)
    answer = answer.replace("###", "")
    answer = answer.replace("---", "")
    answer = re.sub(r"\n{3,}", "\n\n", answer)

    audio_url = None  # ✅ default

    # ✅ ONLY GENERATE VOICE IF INPUT IS VOICE
    if input_type == "voice" or data.get("voice") == True:
        try:
            filename = f"{uuid.uuid4().hex}.mp3"
            out_path = os.path.join(VOICE_DIR, filename)
            
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(generate_tts(answer.strip(), out_path, lang))
                loop.close()
                
                audio_url = f"/voice_audio/{filename}"
                
            except Exception as e:
                print("TTS LOOP ERROR:", e)

        except Exception as e:
            print("TTS ERROR:", e)
            audio_url = None

    return jsonify({
        "success": True,
        "answer": answer.strip(),
        "sources": result.get("sources", []),
        "active_doc": ACTIVE_DOC,
        "audio_url": audio_url  # ✅ IMPORTANT
    }), 200

# ==================== VOICE: SPEECH TO TEXT ====================
@app.route("/stt", methods=["POST"])
def stt():
    if "audio" not in request.files:
        return jsonify({"success": False, "message": "No audio file"}), 400

    audio = request.files["audio"]
    raw_lang = request.form.get("lang")
    preferred_lang = normalize_lang(raw_lang) if raw_lang else None
    
    filename = f"{uuid.uuid4().hex}.webm"
    audio_path = os.path.join(VOICE_DIR, filename)
    audio.save(audio_path)

    # Convert webm to wav for better Whisper compatibility
    
    wav_path = audio_path.replace(".webm", ".wav")
    subprocess.run([
        "ffmpeg", "-y", "-i", audio_path,
        "-ar", "16000", "-ac", "1", wav_path
    ], capture_output=True)

    if os.path.exists(wav_path):
        audio_path = wav_path
        print("WAV file size:", os.path.getsize(wav_path), "bytes")
        
    print("STT preferred_lang:", preferred_lang)
    print("STT saved audio path:", audio_path)

    try:
        out = transcribe_audio(audio_path, lang=preferred_lang or None)

        if isinstance(out, tuple):
            text, lang = out
        else:
            text, lang = out, "en"

        print("STT result text:", text)
        print("STT detected language:", lang)

        return jsonify({
            "success": True,
            "text": text,
            "language": lang
        }), 200

    except Exception as e:
        print("STT ERROR:", e)
        return jsonify({"success": False, "message": f"STT failed: {e}"}), 500
    finally:
        safe_remove(audio_path)
        safe_remove(audio_path.replace(".webm", ".wav"))
    
# ==================== VOICE: TEXT TO SPEECH ====================
@app.route("/tts", methods=["POST"])
def tts():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    lang = normalize_lang(data.get("lang") or "en")

    if not text:
        return jsonify({"success": False, "message": "No text provided"}), 400

    filename = f"{uuid.uuid4().hex}.mp3"
    out_path = os.path.join(VOICE_DIR, filename)

    try:
        asyncio.run(generate_tts(text, out_path, lang))
        return jsonify({"success": True, "audio_url": f"/voice_audio/{filename}"}), 200

    except Exception as e:
        print("TTS ERROR:", e)
        return jsonify({"success": False, "message": f"TTS failed: {e}"}), 500


# ==================== SERVE GENERATED AUDIO ====================
@app.route("/voice_audio/<path:filename>")
def voice_audio(filename):
    return send_from_directory(VOICE_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True)