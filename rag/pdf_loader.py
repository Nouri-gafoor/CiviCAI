import pdfplumber


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts text from a PDF file page by page.
    Returns combined text as a single string.
    """

    extracted_text = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text:
                extracted_text.append(f"\n--- Page {page_number} ---\n{text}")

    return "\n".join(extracted_text)
