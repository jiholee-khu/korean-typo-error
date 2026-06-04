"""Detailed tokenizer analysis from already-computed layerwise_gaps data.

No model loading needed — reads token strings stored in the parquet.
"""
import json
import os
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd


# ─── edit distance helpers ────────────────────────────────────────────────────

def _char_edit_dist(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if s1[i - 1] == s2[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def _token_edit_dist(t1: List[str], t2: List[str]) -> int:
    m, n = len(t1), len(t2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if t1[i - 1] == t2[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def _jaccard(t1: List[str], t2: List[str]) -> float:
    s1, s2 = set(t1), set(t2)
    union = s1 | s2
    if not union:
        return 1.0
    return len(s1 & s2) / len(union)


# ─── per-sample computation ───────────────────────────────────────────────────

def _compute_sample_stats(row: pd.Series) -> dict:
    try:
        clean_tokens: List[str] = json.loads(row["clean_span_tokens"])
        typo_tokens: List[str] = json.loads(row["typo_span_tokens"])
    except Exception:
        clean_tokens, typo_tokens = [], []

    clean_target = str(row.get("clean_target", ""))
    typo_target = str(row.get("typo_target", ""))

    char_dist = _char_edit_dist(clean_target, typo_target)
    tok_dist = _token_edit_dist(clean_tokens, typo_tokens)
    jaccard = _jaccard(clean_tokens, typo_tokens)

    # Amplification: how much does 1 char change → N token changes
    amp = tok_dist / char_dist if char_dist > 0 else float("nan")

    # Subword ratio: tokens that are subwords (Qwen uses Ġ prefix for continuation)
    def subword_rate(tokens):
        if not tokens:
            return float("nan")
        # Qwen tokens: word-start tokens often begin with 'Ġ' or are single chars
        # Subword = token that does NOT start with Ġ and is not the first
        n_subword = sum(
            1 for i, t in enumerate(tokens)
            if i > 0 and not t.startswith("Ġ") and not t.startswith("▁")
        )
        return n_subword / len(tokens)

    return {
        "id": row.get("id"),
        "category_id": row.get("category_id"),
        "subcategory_ko": row.get("subcategory_ko"),
        "subcategory_en": row.get("subcategory_en"),
        "error_rule": row.get("error_rule"),
        "clean_target": clean_target,
        "typo_target": typo_target,
        "char_edit_dist": char_dist,
        "token_edit_dist": tok_dist,
        "token_jaccard": jaccard,
        "amplification_ratio": amp,
        "clean_token_count": len(clean_tokens),
        "typo_token_count": len(typo_tokens),
        "span_token_count_delta": row.get("span_token_count_delta", np.nan),
        "seq_len_delta": row.get("seq_len_delta", np.nan),
        "clean_subword_rate": subword_rate(clean_tokens),
        "typo_subword_rate": subword_rate(typo_tokens),
    }


# ─── main entry ──────────────────────────────────────────────────────────────

def run_tokenizer_analysis(gaps_df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """
    gaps_df should already be filtered to layer_idx == 0 and one rep_type
    (to get one row per sample).
    """
    # Use layer 0, span_mean for one-row-per-sample
    base = gaps_df[
        (gaps_df["layer_idx"] == 0) & (gaps_df["representation_type"] == "span_mean")
    ].copy()

    print(f"[tok] Computing tokenizer stats for {len(base)} samples...")
    records = [_compute_sample_stats(row) for _, row in base.iterrows()]
    tok_df = pd.DataFrame(records)

    # Per-category summary
    cats = tok_df["subcategory_ko"].unique()
    summary_rows = []
    for cat in sorted(cats):
        sub = tok_df[tok_df["subcategory_ko"] == cat]
        summary_rows.append({
            "subcategory_ko": cat,
            "subcategory_en": sub["subcategory_en"].iloc[0],
            "n": len(sub),
            "mean_char_edit": sub["char_edit_dist"].mean(),
            "mean_token_edit": sub["token_edit_dist"].mean(),
            "mean_jaccard": sub["token_jaccard"].mean(),
            "mean_amplification": sub["amplification_ratio"].mean(),
            "std_amplification": sub["amplification_ratio"].std(),
            "mean_span_delta": sub["span_token_count_delta"].mean(),
            "pct_delta_0": (sub["span_token_count_delta"] == 0).mean() * 100,
            "pct_delta_pos": (sub["span_token_count_delta"] > 0).mean() * 100,
            "pct_delta_neg": (sub["span_token_count_delta"] < 0).mean() * 100,
        })
    summary_df = pd.DataFrame(summary_rows)

    tok_df.to_csv(os.path.join(output_dir, "tokenizer_analysis.csv"), index=False)
    summary_df.to_csv(os.path.join(output_dir, "tokenizer_analysis_summary.csv"), index=False)
    print(f"[tok] Saved tokenizer_analysis.csv and tokenizer_analysis_summary.csv")

    return tok_df
