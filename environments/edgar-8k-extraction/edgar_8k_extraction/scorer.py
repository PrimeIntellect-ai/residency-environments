"""Deterministic scoring rubric for SEC Form 8-K structured extraction."""

from __future__ import annotations

import json
import re
from typing import Any

VALID_CATEGORIES = frozenset(
    {
        "cyber_breach",
        "restatement",
        "material_contract",
        "delisting_notice",
        "executive_change",
        "other_8k",
    }
)

SYSTEM_PROMPT = (
    "You are a precision SEC EDGAR filing extraction engine. Read the Form 8-K excerpt "
    "and return ONLY a valid JSON object (no markdown fences) with keys: "
    '"primary_item" (string like "1.05", "1.01", "4.02", "5.02", "3.01"), '
    '"event_category" (one of cyber_breach, restatement, material_contract, delisting_notice, executive_change, other_8k), '
    '"has_exhibit_10_1" (boolean), '
    '"dollar_amounts" (array of strings, e.g. ["$25 million"]), '
    '"key_signals" (array of short lowercase strings from the text).'
)


def _norm_token(value: str) -> str:
    return re.sub(r"[^a-z0-9$.]+", "", str(value).lower())


def _set_f1(pred: list[str], gold: list[str]) -> float:
    p = {_norm_token(x) for x in (pred or []) if _norm_token(x)}
    g = {_norm_token(x) for x in (gold or []) if _norm_token(x)}
    if not g and not p:
        return 1.0
    if not g or not p:
        return 0.0
    inter = len(p & g)
    if inter == 0:
        return 0.0
    prec = inter / len(p)
    rec = inter / len(g)
    return 2.0 * prec * rec / (prec + rec)


def parse_json_response(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if fenced:
        text = fenced.group(1)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def score_completion(raw_text: str, answer: dict[str, Any]) -> dict[str, float]:
    """Return per-criterion metrics and composite reward in [0.0, 1.0]."""
    obj = parse_json_response(raw_text)
    if obj is None:
        return {
            "json_valid": 0.0,
            "item_exact": 0.0,
            "category_exact": 0.0,
            "exhibit_exact": 0.0,
            "entity_f1": 0.0,
            "reward": 0.0,
        }

    json_valid = 1.0
    item_exact = 1.0 if str(obj.get("primary_item", "")).strip() == str(answer["primary_item"]).strip() else 0.0
    cat_exact = (
        1.0
        if str(obj.get("event_category", "")).strip().lower() == str(answer["event_category"]).strip().lower()
        else 0.0
    )
    ex_exact = 1.0 if bool(obj.get("has_exhibit_10_1")) is bool(answer["has_exhibit_10_1"]) else 0.0

    pred_ents = list(obj.get("dollar_amounts") or []) + list(obj.get("key_signals") or [])
    gold_ents = list(answer.get("dollar_amounts") or []) + list(answer.get("key_signals") or [])
    ent_f1 = _set_f1(pred_ents, gold_ents)

    reward = round(
        0.20 * json_valid + 0.35 * item_exact + 0.20 * cat_exact + 0.10 * ex_exact + 0.15 * ent_f1,
        4,
    )
    return {
        "json_valid": json_valid,
        "item_exact": item_exact,
        "category_exact": cat_exact,
        "exhibit_exact": ex_exact,
        "entity_f1": round(ent_f1, 4),
        "reward": reward,
    }
