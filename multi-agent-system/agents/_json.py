"""Tolerant JSON parsing for LLM replies (fences, prose around JSON)."""
from __future__ import annotations
import json, re

def parse_json(raw):
    if isinstance(raw, (dict, list)):
        return raw
    text = re.sub(r"```(?:json)?|```", "", str(raw or "")).strip()
    for candidate in (text,):
        try:
            return json.loads(candidate)
        except Exception:
            pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                continue
    return None

def as_str_list(value, limit=None):
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = [str(v).strip() for v in value if str(v).strip()]
    else:
        items = []
    return items[:limit] if limit else items
