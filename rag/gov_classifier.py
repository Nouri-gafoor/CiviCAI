import re
from typing import Dict

GOV_INDICATORS = [
    "government of india", "govt. of india", "government",
    "ministry", "department", "official",

    "ugc", "nta", "cbse", "aicte", "ugc-net",
    "national eligibility test", "scorecard",
    "admit card", "result", "rank", "percentile",
    "assistant professor", "ph.d",

    "notification", "circular", "order", "gazette",
    "issued by", "reference no", "ref no",
    "certificate", "application form",

    "state government", "district", "collector",
    "tahsildar", "commissioner", "municipality",
    "panchayat",

    "scheme", "beneficiary", "eligibility",
    "income certificate", "caste certificate",

    "gov.in", "nic.in", "nta.ac.in", "ugc.ac.in"
]


def classify_government_doc(text: str) -> Dict:
    text = (text or "").lower()
    text = re.sub(r"\s+", " ", text).strip()

    matched = [k for k in GOV_INDICATORS if k in text]
    score = len(matched)

    if score >= 4:
        confidence = "high"
        is_gov = True
    elif score >= 2:
        confidence = "medium"
        is_gov = True
    else:
        confidence = "low"
        is_gov = False

    return {
        "is_government_doc": is_gov,
        "confidence": confidence,
        "score": score,
        "matched_indicators": matched[:10]
    }
