"""Prompt formatting, baseline text construction, and exact extraction span parsing."""
from __future__ import annotations

import json
import math
import re
from typing import Dict, List, Optional, Tuple


def build_displayed_item(record: Dict) -> str:
    """Format displayed text and structural metadata matching the frozen LLM prompt template."""
    body = record.get("text") or ""
    ts = record.get("published_utc")
    ts_str = ts if ts is not None else "unknown"
    is_reply = bool(record.get("is_reply", False))
    is_quote = bool(record.get("is_quote", False))
    has_media = bool(record.get("has_media", False))
    return (
        f"BODY:\n{body}\n\nDISPLAYED METADATA: "
        f"timestamp={ts_str}; reply={is_reply}; quote={is_quote}; media={has_media}"
    )


def build_baseline_text(record: Dict) -> str:
    """Exact text + structural metadata string used for BGE-M3 and TF-IDF + LR."""
    body = record.get("text") or ""
    is_reply = bool(record.get("is_reply", False))
    is_quote = bool(record.get("is_quote", False))
    has_media = bool(record.get("has_media", False))
    return f"{body}\nis_reply_{is_reply} is_quote_{is_quote} has_media_{has_media}"


def parse_event_spans(raw: str, body: str) -> Tuple[List[str], str, int]:
    """Exact verbatim span parser: validates JSON array and contiguous substrings (<=160 chars)."""
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        obj = json.loads(s)
    except (ValueError, TypeError):
        return [], "INVALID_JSON", 0
    if not isinstance(obj, list) or any(not isinstance(x, str) for x in obj):
        return [], "INVALID_SCHEMA", 0

    good: List[str] = []
    bad = 0
    for span in obj:
        if not span or len(span) > 160 or span not in body:
            bad += 1
            continue
        if span not in good:
            good.append(span)
    good.sort(key=body.index)
    return good[:3], ("INVALID_SPANS" if bad else "OK"), bad


def _strip_trailing_commas(text: str) -> str:
    out: List[str] = []
    in_string = escaped = False
    for i, ch in enumerate(text):
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
            out.append(ch)
        elif ch == ",":
            j = i + 1
            while j < len(text) and text[j].isspace():
                j += 1
            if j < len(text) and text[j] in "]}":
                continue
            out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def _first_json_array(text: str) -> Optional[str]:
    start = text.find("[")
    while start >= 0:
        depth = 0
        in_string = escaped = False
        for end in range(start, len(text)):
            ch = text[end]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    return text[start : end + 1]
        start = text.find("[", start + 1)
    return None


def deterministic_json_repair(raw: str, body: str) -> Tuple[List[str], str, int]:
    """Deterministic JSON array extraction and trailing-comma cleanup (never treats INVALID_SPANS as OK)."""
    spans, status, invalid = parse_event_spans(raw, body)
    if status != "INVALID_JSON":
        return spans, status, invalid
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    arr = _first_json_array(text)
    if arr is None:
        return [], "INVALID_JSON", 0
    fixed = _strip_trailing_commas(arr)
    try:
        val = json.loads(fixed)
    except Exception:
        return [], "INVALID_JSON", 0
    if not isinstance(val, list) or any(not isinstance(x, str) for x in val):
        return [], "INVALID_SCHEMA", invalid
    return parse_event_spans(json.dumps(val, ensure_ascii=False), body)


def classify_extraction_state(
    spans: List[str],
    gen_status: str,
    val_logits: List[float],
) -> Tuple[str, str]:
    """Map extraction outcome cleanly to VALID_SCORE, VALID_EMPTY, or TECH_FAILURE + subtype.

    Critically, INVALID_SPANS with 0 valid spans maps to TECH_FAILURE (never VALID_EMPTY).
    """
    if spans and len(val_logits) == len(spans) and all(math.isfinite(v) for v in val_logits):
        return "VALID_SCORE", "NONE"
    if not spans and gen_status == "OK":
        return "VALID_EMPTY", "VALID_EMPTY"
    if gen_status in ("INVALID_JSON", "INVALID_SCHEMA", "INVALID_SPANS", "MODEL_ERROR"):
        return "TECH_FAILURE", gen_status
    return "TECH_FAILURE", "NON_FINITE_LOGIT"
