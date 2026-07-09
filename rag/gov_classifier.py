import re
from typing import Dict, List, Tuple

# ✅ Strong indicators: rarely appear in normal documents
STRONG_INDICATORS: List[str] = [
    # Government domains (very strong)
    ".gov.in", "gov.in", ".nic.in", "nic.in",

    # Indian govt portals commonly used
    "uidai", "digilocker", "parivahan", "incometax", "passport seva",
    "epfo", "esic", "ndhm", "cowin", "umang",

    # Official identifiers
    "government of india", "bharat sarkar",
    "ministry of", "department of",
    "gazette of india","government of kerala",

    # Common form terms
    "application form", "acknowledgement", "application no", "reference no",
    "office order", "notification no", "circular no"
]

# ⚠️ Weak indicators: can appear in normal docs too
WEAK_INDICATORS: List[str] = [
    "government", "ministry", "department", "official",
    "certificate", "scheme", "beneficiary", "eligibility",
    "district", "collector", "tahsildar", "municipality", "panchayat",
    "issued by", "signature", "seal", "date of issue"
]

# ✅ Patterns that look like official numbers (strong)
PATTERNS: List[Tuple[str, int]] = [
    (r"\bref(?:erence)?\s*no[:\-]?\s*[a-z0-9\/\-]{4,}\b", 3),
    (r"\bapplication\s*no[:\-]?\s*[a-z0-9\/\-]{4,}\b", 2),
    (r"\bnotification\s*no[:\-]?\s*[a-z0-9\/\-]{4,}\b", 2),
    (r"\boffice\s*order\s*no[:\-]?\s*[a-z0-9\/\-]{4,}\b", 2),
]

def classify_government_doc(text: str) -> Dict:
    t = (text or "").lower()
    t = re.sub(r"\s+", " ", t).strip()

    strong_hits = [k for k in STRONG_INDICATORS if k in t]
    weak_hits = [k for k in WEAK_INDICATORS if k in t]

    score = 0
    score += 3 * len(strong_hits)     # ✅ strong weight
    score += 1 * len(weak_hits)       # weak weight

    pattern_hits = []
    for pat, pts in PATTERNS:
        if re.search(pat, t):
            score += pts
            pattern_hits.append(pat)

    # ✅ Decision logic (tuneable)
    # Government-only strict mode: require at least one strong indicator OR a strong pattern
    has_strong = len(strong_hits) > 0
    has_pattern = len(pattern_hits) > 0

    # Balanced decision
    if has_strong:
        is_gov = True
    elif has_pattern and score >= 5:
        is_gov = True
    elif score >= 6:
        is_gov = True
    else:
        is_gov = False

    if score >= 8:
        confidence = "high"
    elif score >= 4:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "is_government_doc": is_gov,
        "confidence": confidence,
        "score": score,
        "matched_strong": strong_hits[:10],
        "matched_weak": weak_hits[:10],
        "matched_patterns": pattern_hits[:5]
    }