import re
from typing import List


def chunk_text(text: str, max_chars: int = 1200, overlap_chars: int = 200) -> List[str]:
    """
    Split text into chunks suitable for retrieval.
    - Prefers paragraph boundaries
    - Keeps chunks under max_chars
    - Adds overlap to preserve context

    Args:
        text: extracted full document text
        max_chars: max characters per chunk (safe default)
        overlap_chars: characters to overlap between chunks

    Returns:
        List of chunk strings
    """
    text = (text or "").strip()
    if not text:
        return []

    # Normalize whitespace
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Split by paragraphs
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    current = ""

    for para in paragraphs:
        # If adding this paragraph stays within limit, add it
        if len(current) + len(para) + 2 <= max_chars:
            current = (current + "\n\n" + para).strip() if current else para
        else:
            # Save current chunk
            if current:
                chunks.append(current)

            # If paragraph itself is huge, split it
            if len(para) > max_chars:
                start = 0
                while start < len(para):
                    end = start + max_chars
                    chunks.append(para[start:end])
                    start = end - overlap_chars if overlap_chars > 0 else end
            else:
                current = para

    # Add final chunk
    if current:
        chunks.append(current)

    # Apply overlap between chunks (soft overlap)
    if overlap_chars > 0 and len(chunks) > 1:
        overlapped = []
        for i, ch in enumerate(chunks):
            if i == 0:
                overlapped.append(ch)
            else:
                prev = chunks[i - 1]
                overlap = prev[-overlap_chars:] if len(prev) > overlap_chars else prev
                overlapped.append((overlap + "\n" + ch).strip())
        chunks = overlapped

    return chunks
