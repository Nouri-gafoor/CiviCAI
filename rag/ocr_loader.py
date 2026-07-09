import pytesseract
from pdf2image import convert_from_path

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_PATH = r"C:\Release-25.12.0-0\poppler-25.12.0\Library\bin"

def extract_text_from_scanned_pdf(pdf_path: str) -> str:
    try:
        pages = convert_from_path(pdf_path, dpi=300, poppler_path=POPPLER_PATH)
    except Exception as e:
        print("OCR convert error:", e)
        return ""

    texts = []
    for i, img in enumerate(pages, start=1):
        txt = pytesseract.image_to_string(img, lang="eng")
        if txt and txt.strip():
            texts.append(f"\n--- OCR Page {i} ---\n{txt}")

    return "\n".join(texts)