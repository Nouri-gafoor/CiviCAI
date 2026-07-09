# CiViC AI — Intelligent Government Document Assistant

CiViC AI is an AI-powered web application that helps citizens understand government documents. Users upload PDFs or images and ask questions in natural language; the system retrieves relevant information from the document and generates accurate, context-aware answers.

## Features
- **RAG (Retrieval-Augmented Generation)** pipeline using FAISS for semantic search over document content
- **OCR** support for scanned/image-based documents
- **Multilingual voice interaction** — Speech-to-Text (Whisper) and Text-to-Speech (gTTS) for accessibility, with bilingual (English/Malayalam) support
- Built and tested across 5 different government document types, achieving 80–90% response accuracy

## Tech Stack
- **Backend:** Python, Flask
- **Retrieval:** FAISS (vector store), Gemini LLM
- **OCR:** Tesseract
- **Speech:** Whisper (STT), gTTS (TTS)
- **Frontend:** HTML/CSS templates (Flask-rendered)

## Project Structure
app.py            → Main Flask application entry point
rag/              → RAG pipeline: chunking, embeddings, OCR/PDF loading, retrieval, and generation logic
voice/            → Speech-to-text and text-to-speech modules
static/           → CSS/JS assets
templates/        → HTML templates
## How It Works
1. User uploads a PDF or image document
2. OCR extracts text if the document is scanned or image-based
3. Text is chunked and embedded, then indexed with FAISS
4. User asks a question — the system retrieves the most relevant chunks and generates an answer using Gemini LLM
5. Users can interact via voice (English/Malayalam), with answers converted to speech

## Status
Built as an academic project for MCA coursework. `.env` and test document uploads are excluded from this repo for privacy/security.

## Author
Fathima Nourin K P — [LinkedIn](https://linkedin.com/in/fathima-nourin-k-p-95b217242)
