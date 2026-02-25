import os
import uuid
import io
import json
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from PIL import Image

from rag.pdf_loader import extract_text_from_pdf
from rag.chunking import chunk_text
from rag.gov_classifier import classify_government_doc
from rag.embeddings import embed_texts, embedding_dim, model_name
from rag.vector_db import FaissVectorStore
from rag.gemini_pipeline import GeminiRAGPipeline

app = Flask(__name__)

# ==================== ACTIVE DOCUMENT (for multi-question on one PDF) ====================
ACTIVE_DOC = None          # stored_name of last uploaded PDF
ACTIVE_ORIGINAL = None     # original filename (nice for UI)

# ==================== PATH CONFIG ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
RAW_DIR = os.path.join(UPLOADS_DIR, "raw")
PROCESSED_DIR = os.path.join(UPLOADS_DIR, "processed")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# ==================== SETTINGS ====================
ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg"}
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

# ==================== VECTOR STORE ====================
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "vector_store")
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
    try:
        data = file_storage.read()
        file_storage.stream.seek(0)
        img = Image.open(io.BytesIO(data))
        img.verify()
        return img.format.lower() in {"jpeg", "png"}
    except Exception:
        return False
    finally:
        file_storage.stream.seek(0)


# ==================== PAGES ====================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/assistant")
def assistant():
    return render_template("assistant.html")


# ==================== ACTIVE DOC INFO (optional for UI) ====================
@app.route("/active_doc", methods=["GET"])
def active_doc():
    global ACTIVE_DOC, ACTIVE_ORIGINAL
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


# ==================== UPLOAD ROUTE ====================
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

    # Strong validation
    if ext == "pdf" and not is_real_pdf(file):
        return jsonify({"success": False, "message": "Invalid PDF file"}), 400

    if ext in {"jpg", "jpeg", "png"} and not is_real_image(file):
        return jsonify({"success": False, "message": "Invalid image file"}), 400

    # Save RAW file
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    raw_path = os.path.join(RAW_DIR, unique_name)
    file.save(raw_path)

    # ✅ Only PDF supported now (OCR pending for images)
    if ext != "pdf":
        return jsonify({
            "success": True,
            "message": "Uploaded image successfully, but OCR is not implemented yet.",
            "original_name": original_name,
            "stored_name": unique_name,
            "text_extracted": False,
            "chunk_count": 0,
            "vectors_added": 0,
            "total_vectors": store.count()
        }), 200

    extracted_text = extract_text_from_pdf(raw_path) or ""
    extracted_ok = bool(extracted_text.strip())

    # Save extracted text
    txt_name = unique_name.rsplit(".", 1)[0] + ".txt"
    processed_txt_path = os.path.join(PROCESSED_DIR, txt_name)
    with open(processed_txt_path, "w", encoding="utf-8") as f:
        f.write(extracted_text)

    if not extracted_ok:
        return jsonify({
            "success": True,
            "message": "Uploaded successfully, but no text was extracted (scanned PDF). OCR needed.",
            "original_name": original_name,
            "stored_name": unique_name,
            "text_extracted": False,
            "chunk_count": 0,
            "vectors_added": 0,
            "total_vectors": store.count()
        }), 200

    gov_result = classify_government_doc(extracted_text)

    chunks = chunk_text(extracted_text, max_chars=1200, overlap_chars=200)
    chunk_count = len(chunks)

    # Save chunks JSON (optional)
    chunks_json_name = unique_name.rsplit(".", 1)[0] + "_chunks.json"
    chunks_json_path = os.path.join(PROCESSED_DIR, chunks_json_name)
    payload = {
        "source_pdf": unique_name,
        "original_name": original_name,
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

        # ✅ store chunk_text inside metadata for reliable answers
        metadatas = [{
            "stored_name": unique_name,
            "original_name": original_name,
            "chunk_id": i,
            "chunk_text": ch,
            "text_preview": ch[:200],
            "government_check": gov_result
        } for i, ch in enumerate(chunks)]

        vectors_added = store.add(vectors, metadatas)

    # ✅ Set active doc so user can ask multiple questions on it
    ACTIVE_DOC = unique_name
    ACTIVE_ORIGINAL = original_name

    return jsonify({
        "success": True,
        "message": "Uploaded successfully. You can now ask multiple questions about this document.",
        "original_name": original_name,
        "stored_name": unique_name,
        "active_doc": unique_name,
        "text_extracted": True,
        "chunk_count": chunk_count,
        "chunks_file": chunks_json_name,
        "gov_doc": gov_result.get("is_government_doc", False),
        "gov_confidence": gov_result.get("confidence", "low"),
        "gov_score": gov_result.get("score", 0),
        "vectors_added": vectors_added,
        "total_vectors": store.count()
    }), 200


# ==================== ASK ROUTE (FILTERED TO ACTIVE DOC) ====================
@app.route("/ask", methods=["POST"])
def ask():
    global ACTIVE_DOC

    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify({"success": False, "message": "Please type a question."}), 400

    if store.count() == 0:
        return jsonify({
            "success": True,
            "answer": "No documents uploaded yet. Upload a text-based PDF first.",
            "sources": []
        }), 200

    if pipeline is None:
        return jsonify({
            "success": True,
            "answer": "⚠️ Gemini is not configured. Set GEMINI_API_KEY and restart the app.",
            "sources": []
        }), 200

    if ACTIVE_DOC is None:
        return jsonify({
            "success": True,
            "answer": "Please upload a document first, then ask questions.",
            "sources": []
        }), 200

    # ✅ Ask only within active document (accuracy boost)
    result = pipeline.answer(question, top_k=10, active_doc=ACTIVE_DOC)

    return jsonify({
        "success": True,
        "answer": result.get("answer", "Not found in the uploaded document."),
        "sources": result.get("sources", []),
        "active_doc": ACTIVE_DOC
    }), 200


if __name__ == "__main__":
    app.run(debug=True)