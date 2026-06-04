"""Character-span to token-index alignment with offset_mapping.

Supports context_mode: sentence | strong_sentence | target_only
"""
from typing import Dict, List, Optional, Tuple
import pandas as pd


# ─── text / char-span extraction ─────────────────────────────────────────────

def _validate_span(text: str, start: int, end: int, target: str) -> bool:
    if start is None or end is None:
        return False
    try:
        start, end = int(start), int(end)
    except (TypeError, ValueError):
        return False
    if not (0 <= start < end <= len(text)):
        return False
    return text[start:end] == target


def _find_first(text: str, target: str) -> Tuple[Optional[int], Optional[int]]:
    idx = text.find(target)
    if idx == -1:
        return None, None
    return idx, idx + len(target)


def get_texts_and_spans(
    row: pd.Series,
    context_mode: str,
) -> Tuple[Optional[str], Optional[str], Optional[Tuple[int, int]], Optional[Tuple[int, int]], Optional[str]]:
    """
    Returns (clean_text, typo_text, clean_char_span, typo_char_span, skip_reason).
    skip_reason is None on success.
    """
    clean_target = str(row.get("clean_target", ""))
    typo_target = str(row.get("typo_target", ""))

    if context_mode == "target_only":
        if not clean_target or not typo_target:
            return None, None, None, None, "empty clean_target or typo_target"
        return (
            clean_target,
            typo_target,
            (0, len(clean_target)),
            (0, len(typo_target)),
            None,
        )

    if context_mode == "sentence":
        clean_text = str(row.get("clean_text", row.get("clean_sentence", "")))
        typo_text = str(row.get("typo_text", row.get("typo_sentence", "")))
        cs, ce = row.get("clean_span_start"), row.get("clean_span_end")
        ts, te = row.get("typo_span_start"), row.get("typo_span_end")
    elif context_mode == "strong_sentence":
        clean_text = str(row.get("strong_clean_sentence", ""))
        typo_text = str(row.get("strong_typo_sentence", ""))
        cs = ce = ts = te = None  # always re-find below
    else:
        return None, None, None, None, f"unknown context_mode: {context_mode}"

    if not clean_text or not typo_text:
        return None, None, None, None, "empty clean_text or typo_text"

    # ── clean span ────────────────────────────────────────────────────────────
    if context_mode == "sentence" and _validate_span(clean_text, cs, ce, clean_target):
        clean_span = (int(cs), int(ce))
    else:
        cs2, ce2 = _find_first(clean_text, clean_target)
        if cs2 is None:
            return None, None, None, None, f"clean_target not found in clean_text"
        clean_span = (cs2, ce2)

    # ── typo span ─────────────────────────────────────────────────────────────
    if context_mode == "sentence" and _validate_span(typo_text, ts, te, typo_target):
        typo_span = (int(ts), int(te))
    else:
        ts2, te2 = _find_first(typo_text, typo_target)
        if ts2 is None:
            return None, None, None, None, f"typo_target not found in typo_text"
        typo_span = (ts2, te2)

    return clean_text, typo_text, clean_span, typo_span, None


# ─── token alignment ──────────────────────────────────────────────────────────

def align_span_to_tokens(
    encoding,          # tokenizer output dict (batch=1)
    char_span: Tuple[int, int],
    tokenizer,
) -> Optional[Dict]:
    """
    Map a character-level span to token indices using offset_mapping.

    Returns dict with:
        indices          : List[int]  — token positions overlapping the span
        post_idx         : Optional[int] — first non-special token after span
        post_fallback    : bool
        seq_len          : int
        token_ids        : List[int]
        tokens           : List[str]

    Returns None if offset_mapping is unavailable.
    """
    if "offset_mapping" not in encoding or encoding["offset_mapping"] is None:
        return None

    input_ids: List[int] = encoding["input_ids"][0].tolist()
    offset_mapping: List[Tuple[int, int]] = encoding["offset_mapping"][0].tolist()
    seq_len = len(input_ids)

    span_start, span_end = char_span
    indices: List[int] = []

    for i, (tok_s, tok_e) in enumerate(offset_mapping):
        if tok_s == 0 and tok_e == 0:
            continue  # special token (BOS/EOS/CLS/SEP/PAD)
        if tok_s < span_end and tok_e > span_start:
            indices.append(i)

    if not indices:
        return {
            "indices": [],
            "post_idx": None,
            "post_fallback": False,
            "seq_len": seq_len,
            "token_ids": [],
            "tokens": [],
        }

    # ── post_span: first non-special token after the last span token ──────────
    post_idx: Optional[int] = None
    post_fallback = False

    for i in range(indices[-1] + 1, seq_len):
        ts, te = offset_mapping[i]
        if ts == 0 and te == 0:
            continue  # special token
        post_idx = i
        break

    if post_idx is None:
        post_fallback = True

    # ── collect token strings / ids ───────────────────────────────────────────
    span_ids = [input_ids[i] for i in indices]
    span_tokens = tokenizer.convert_ids_to_tokens(span_ids)

    return {
        "indices": indices,
        "post_idx": post_idx,
        "post_fallback": post_fallback,
        "seq_len": seq_len,
        "token_ids": span_ids,
        "tokens": span_tokens if span_tokens else [],
    }


def tokenize_with_offsets(tokenizer, text: str):
    """
    Tokenize text and return encoding dict including offset_mapping.
    Returns None if tokenizer does not support offset_mapping.
    """
    try:
        enc = tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            add_special_tokens=True,
        )
    except Exception:
        # Tokenizer does not support offset_mapping
        return None

    if "offset_mapping" not in enc:
        return None

    # Separate offset_mapping from model inputs
    offset_mapping = enc.pop("offset_mapping")
    model_inputs = {k: v for k, v in enc.items() if k != "offset_mapping"}

    return {
        "inputs": model_inputs,
        "input_ids": enc["input_ids"],
        "offset_mapping": offset_mapping,
    }
