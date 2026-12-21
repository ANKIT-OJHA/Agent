"""Tolerant JSON extraction from LLM replies (shared by personal agents)."""
from __future__ import annotations
import json, re

def parse_json(raw: str):
    raw = re.sub(r"```(?:json)?", "", raw or "").strip()
    for pattern in (r"\{.*\}", r"\[.*\]"):
        m = re.search(pattern, raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except (json.JSONDecodeError, TypeError):
                continue
    return None

def as_str_list(value, limit=8):
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()][:limit]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []
