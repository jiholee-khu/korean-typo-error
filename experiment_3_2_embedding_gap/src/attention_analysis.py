"""Optional attention analysis for Experiment 3.2.

Loads model with attn_implementation='eager' (disables FlashAttention so
weights are returned), then computes per-layer attention entropy and span-focus
metrics for a subset of samples.
"""
import os
import sys
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .span_alignment import get_texts_and_spans, tokenize_with_offsets, align_span_to_tokens
from .config import ExpConfig


# ─── attention metric helpers ─────────────────────────────────────────────────

def _entropy(attn: torch.Tensor) -> float:
    """attn: (num_heads, seq_len, seq_len) → scalar mean entropy."""
    eps = 1e-12
    ent = -(attn * (attn + eps).log()).sum(dim=-1)   # (heads, seq)
    return ent.mean().item()


def _span_focus(attn: torch.Tensor, span_idx: List[int], seq_len: int) -> float:
    """Mean attention weight FROM non-span queries TO span key positions."""
    if not span_idx:
        return 0.0
    valid = [i for i in span_idx if i < seq_len]
    if not valid:
        return 0.0
    span_mask = torch.zeros(seq_len, dtype=torch.bool)
    for i in valid:
        span_mask[i] = True
    non_span = ~span_mask
    if not non_span.any():
        return attn[:, :, span_mask].mean().item()
    return attn[:, non_span, :][:, :, span_mask].mean().item()


def _post_to_span(attn: torch.Tensor, span_idx: List[int],
                  post_idx: Optional[int], seq_len: int) -> float:
    """Attention from the post-span token to span positions."""
    if post_idx is None or not span_idx or post_idx >= seq_len:
        return 0.0
    valid = [i for i in span_idx if i < seq_len]
    if not valid:
        return 0.0
    span_mask = torch.zeros(seq_len, dtype=torch.bool)
    for i in valid:
        span_mask[i] = True
    return attn[:, post_idx, span_mask].mean().item()


def _non_span_entropy(attn: torch.Tensor, span_idx: List[int], seq_len: int) -> float:
    """Mean attention entropy computed only over non-span query rows."""
    valid = [i for i in span_idx if i < seq_len]
    if not valid:
        return _entropy(attn)
    span_mask = torch.zeros(seq_len, dtype=torch.bool)
    for i in valid:
        span_mask[i] = True
    non_span_rows = (~span_mask).nonzero(as_tuple=True)[0]
    if len(non_span_rows) == 0:
        return 0.0
    sub = attn[:, non_span_rows, :]   # (heads, n_non_span, seq_len)
    eps = 1e-12
    ent = -(sub * (sub + eps).log()).sum(dim=-1)
    return ent.mean().item()


def _non_span_to_non_span(attn: torch.Tensor, span_idx: List[int], seq_len: int) -> float:
    """Mean attention weight where both query and key are non-span tokens."""
    valid = [i for i in span_idx if i < seq_len]
    if not valid:
        return attn.mean().item()
    span_mask = torch.zeros(seq_len, dtype=torch.bool)
    for i in valid:
        span_mask[i] = True
    non_span = ~span_mask
    if not non_span.any():
        return 0.0
    return attn[:, non_span, :][:, :, non_span].mean().item()


def _span_to_non_span(attn: torch.Tensor, span_idx: List[int], seq_len: int) -> float:
    """Mean attention weight FROM span tokens TO non-span tokens."""
    valid = [i for i in span_idx if i < seq_len]
    if not valid:
        return 0.0
    span_mask = torch.zeros(seq_len, dtype=torch.bool)
    for i in valid:
        span_mask[i] = True
    non_span = ~span_mask
    if not non_span.any():
        return 0.0
    return attn[:, span_mask, :][:, :, non_span].mean().item()


# ─── per-sample ───────────────────────────────────────────────────────────────

def _process_attention_sample(
    row: pd.Series,
    tokenizer,
    model,
    cfg: ExpConfig,
    device: torch.device,
) -> Optional[List[Dict]]:
    clean_text, typo_text, clean_char_span, typo_char_span, reason = get_texts_and_spans(
        row, cfg.context_mode
    )
    if reason:
        return None

    clean_enc = tokenize_with_offsets(tokenizer, clean_text)
    typo_enc = tokenize_with_offsets(tokenizer, typo_text)
    if clean_enc is None or typo_enc is None:
        return None

    clean_align = align_span_to_tokens(clean_enc, clean_char_span, tokenizer)
    typo_align = align_span_to_tokens(typo_enc, typo_char_span, tokenizer)
    if not clean_align or not typo_align:
        return None
    if not clean_align["indices"] or not typo_align["indices"]:
        return None

    def forward(enc):
        inputs = {k: v.to(device) for k, v in enc["inputs"].items()}
        with torch.inference_mode():
            out = model(**inputs, output_attentions=True, output_hidden_states=False)
        return out.attentions   # tuple of (1, heads, seq, seq) or None

    clean_attn = forward(clean_enc)
    typo_attn = forward(typo_enc)
    if clean_attn is None or typo_attn is None:
        return None

    c_seq = clean_enc["input_ids"].shape[-1]
    t_seq = typo_enc["input_ids"].shape[-1]

    rows = []
    for l_idx, (ca, ta) in enumerate(zip(clean_attn, typo_attn)):
        ca = ca[0].float().cpu()   # (heads, seq_c, seq_c)
        ta = ta[0].float().cpu()   # (heads, seq_t, seq_t)

        c_ent = _entropy(ca)
        t_ent = _entropy(ta)
        c_sf = _span_focus(ca, clean_align["indices"], c_seq)
        t_sf = _span_focus(ta, typo_align["indices"], t_seq)
        c_ps = _post_to_span(ca, clean_align["indices"], clean_align.get("post_idx"), c_seq)
        t_ps = _post_to_span(ta, typo_align["indices"], typo_align.get("post_idx"), t_seq)

        # new: non-span region behavior
        c_nse = _non_span_entropy(ca, clean_align["indices"], c_seq)
        t_nse = _non_span_entropy(ta, typo_align["indices"], t_seq)
        c_nn = _non_span_to_non_span(ca, clean_align["indices"], c_seq)
        t_nn = _non_span_to_non_span(ta, typo_align["indices"], t_seq)
        c_sn = _span_to_non_span(ca, clean_align["indices"], c_seq)
        t_sn = _span_to_non_span(ta, typo_align["indices"], t_seq)

        rows.append({
            "id": row.get("id"),
            "category_id": row.get("category_id"),
            "subcategory_ko": row.get("subcategory_ko"),
            "subcategory_en": row.get("subcategory_en"),
            "layer_idx": l_idx,
            "clean_entropy": c_ent,
            "typo_entropy": t_ent,
            "entropy_diff": t_ent - c_ent,
            "clean_span_focus": c_sf,
            "typo_span_focus": t_sf,
            "span_focus_diff": t_sf - c_sf,
            "clean_post_to_span": c_ps,
            "typo_post_to_span": t_ps,
            "post_to_span_diff": t_ps - c_ps,
            # non-span region
            "clean_non_span_entropy": c_nse,
            "typo_non_span_entropy": t_nse,
            "non_span_entropy_diff": t_nse - c_nse,
            "clean_non_span_to_non_span": c_nn,
            "typo_non_span_to_non_span": t_nn,
            "non_span_to_non_span_diff": t_nn - c_nn,
            "clean_span_to_non_span": c_sn,
            "typo_span_to_non_span": t_sn,
            "span_to_non_span_diff": t_sn - c_sn,
        })
    return rows


# ─── main entry ───────────────────────────────────────────────────────────────

def run_attention_analysis(
    cfg: ExpConfig,
    gaps_df: pd.DataFrame,
    samples_per_category: int,
    output_dir: str,
) -> Optional[pd.DataFrame]:
    print("[attn] Loading model with attn_implementation='eager' for attention extraction...")

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel

    cache_dir = cfg.cache_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name, cache_dir=cache_dir, use_fast=True, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        if cfg.model_type == "causal_lm":
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model_name,
                cache_dir=cache_dir,
                dtype=dtype,
                attn_implementation="eager",   # required to get attention weights
                trust_remote_code=True,
            ).to(device)
        else:
            model = AutoModel.from_pretrained(
                cfg.model_name,
                cache_dir=cache_dir,
                dtype=dtype,
                attn_implementation="eager",
                trust_remote_code=True,
            ).to(device)
    except Exception as e:
        print(f"[attn] Failed to load model: {e}", file=sys.stderr)
        return None

    model.eval()
    print(f"[attn] Model loaded on {device}")

    # Sample subset from data
    base = gaps_df[
        (gaps_df["layer_idx"] == 0) & (gaps_df["representation_type"] == "span_mean")
    ].copy()

    sampled_ids = []
    for _, grp in base.groupby("category_id"):
        sampled_ids.extend(
            grp.sample(min(len(grp), samples_per_category), random_state=42)["id"].tolist()
        )
    subset = base[base["id"].isin(sampled_ids)].reset_index(drop=True)
    print(f"[attn] Processing {len(subset)} samples ({samples_per_category} per category)...")

    all_rows = []
    from tqdm import tqdm
    for _, row in tqdm(subset.iterrows(), total=len(subset), desc="Attention"):
        result = _process_attention_sample(row, tokenizer, model, cfg, device)
        if result:
            all_rows.extend(result)

    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    if not all_rows:
        print("[attn] No attention data collected (model may not support output_attentions).")
        return None

    attn_df = pd.DataFrame(all_rows)

    # Per-category per-layer summary
    summary = (
        attn_df.groupby(["category_id", "subcategory_ko", "subcategory_en", "layer_idx"])
        .agg(
            n=("entropy_diff", "count"),
            mean_entropy_diff=("entropy_diff", "mean"),
            std_entropy_diff=("entropy_diff", "std"),
            mean_span_focus_diff=("span_focus_diff", "mean"),
            mean_post_to_span_diff=("post_to_span_diff", "mean"),
            mean_clean_entropy=("clean_entropy", "mean"),
            mean_typo_entropy=("typo_entropy", "mean"),
            # non-span region
            mean_non_span_entropy_diff=("non_span_entropy_diff", "mean"),
            mean_non_span_to_non_span_diff=("non_span_to_non_span_diff", "mean"),
            mean_span_to_non_span_diff=("span_to_non_span_diff", "mean"),
            mean_clean_non_span_entropy=("clean_non_span_entropy", "mean"),
            mean_typo_non_span_entropy=("typo_non_span_entropy", "mean"),
        )
        .reset_index()
    )

    attn_df.to_csv(os.path.join(output_dir, "attention_metrics.csv"), index=False)
    summary.to_csv(os.path.join(output_dir, "attention_summary.csv"), index=False)
    print(f"[attn] Saved attention_metrics.csv and attention_summary.csv")

    return summary
