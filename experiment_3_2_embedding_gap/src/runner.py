"""Main experiment loop for Experiment 3.2: Embedding Gap Analysis."""
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .config import ExpConfig
from .data_loader import load_data
from .metrics import cosine_gap, get_representation
from .model_loader import load_model
from .span_alignment import (
    align_span_to_tokens,
    get_texts_and_spans,
    tokenize_with_offsets,
)


# ─── baseline gap helpers ─────────────────────────────────────────────────────

def _compute_baseline_gaps(
    hs: torch.Tensor,
    span_indices: List[int],
    offset_mapping: List[Tuple[int, int]],
    n_pairs: int = 6,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute intra-clean-sentence gap baselines without any typo involvement.

    Returns:
        baseline_gap      : mean cosine gap between random non-span token pairs
        span_context_gap  : mean cosine gap between span tokens and random non-span tokens
    """
    seq_len = hs.shape[0]
    span_set = set(span_indices)

    non_span = [
        i for i in range(seq_len)
        if i not in span_set
        and i < len(offset_mapping)
        and not (offset_mapping[i][0] == 0 and offset_mapping[i][1] == 0)
    ]

    # baseline: random non-span token pairs
    baseline_gap = None
    if len(non_span) >= 2:
        rng = np.random.default_rng(42)
        sampled = rng.choice(non_span, size=min(n_pairs, len(non_span)), replace=False).tolist()
        gaps = [
            cosine_gap(hs[sampled[i]], hs[sampled[j]])[1]
            for i in range(len(sampled))
            for j in range(i + 1, len(sampled))
        ]
        if gaps:
            baseline_gap = float(np.mean(gaps))

    # span vs context: clean span tokens vs random non-span tokens
    span_context_gap = None
    valid_span = [i for i in span_indices if i < seq_len]
    if valid_span and len(non_span) >= 1:
        rng2 = np.random.default_rng(43)
        sampled_ns = rng2.choice(non_span, size=min(n_pairs, len(non_span)), replace=False).tolist()
        gaps2 = [
            cosine_gap(hs[si], hs[ni])[1]
            for si in valid_span
            for ni in sampled_ns
        ]
        if gaps2:
            span_context_gap = float(np.mean(gaps2))

    return baseline_gap, span_context_gap


def _find_non_span_pairs(
    clean_input_ids: List[int],
    typo_input_ids: List[int],
    clean_span_indices: List[int],
    typo_span_indices: List[int],
    clean_offset: List[Tuple[int, int]],
    typo_offset: List[Tuple[int, int]],
    n_pairs: int = 6,
    seed: int = 44,
) -> List[Tuple[int, int]]:
    """
    Return (clean_idx, typo_idx) pairs pointing at the SAME non-span token across both
    sentences.  Tokens before the span align by identical position; tokens after the
    span align by a shift of (typo_span_len − clean_span_len).  Pairs are kept only if
    the token IDs match, which guards against subword leak at the span boundary.
    """
    if not clean_span_indices or not typo_span_indices:
        return []

    clean_start = clean_span_indices[0]
    clean_end = clean_span_indices[-1] + 1
    typo_start = typo_span_indices[0]
    typo_end = typo_span_indices[-1] + 1

    pairs: List[Tuple[int, int]] = []

    # before-span: identical positions, identical token IDs
    common_before = min(clean_start, typo_start)
    for i in range(common_before):
        if i >= len(clean_offset) or i >= len(typo_offset):
            break
        if clean_offset[i][0] == 0 and clean_offset[i][1] == 0:
            continue
        if typo_offset[i][0] == 0 and typo_offset[i][1] == 0:
            continue
        if clean_input_ids[i] == typo_input_ids[i]:
            pairs.append((i, i))

    # after-span: shifted index
    shift = typo_end - clean_end
    clen = len(clean_input_ids)
    tlen = len(typo_input_ids)
    for i in range(clean_end, clen):
        j = i + shift
        if j < 0 or j >= tlen:
            continue
        if i >= len(clean_offset) or j >= len(typo_offset):
            continue
        if clean_offset[i][0] == 0 and clean_offset[i][1] == 0:
            continue
        if typo_offset[j][0] == 0 and typo_offset[j][1] == 0:
            continue
        if clean_input_ids[i] == typo_input_ids[j]:
            pairs.append((i, j))

    if len(pairs) > n_pairs:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(pairs), size=n_pairs, replace=False).tolist()
        pairs = [pairs[k] for k in chosen]

    return pairs


def _compute_cross_non_span_gap(
    clean_hs: torch.Tensor,
    typo_hs: torch.Tensor,
    non_span_pairs: List[Tuple[int, int]],
) -> Optional[float]:
    """Mean cosine gap between matched non-span tokens across clean / typo sentences."""
    if not non_span_pairs:
        return None
    gaps = [cosine_gap(clean_hs[i], typo_hs[j])[1] for (i, j) in non_span_pairs]
    return float(np.mean(gaps)) if gaps else None


# ─── per-sample processing ────────────────────────────────────────────────────

def _process_sample(
    row: pd.Series,
    tokenizer,
    model,
    cfg: ExpConfig,
    num_layers: int,
) -> Tuple[Optional[List[Dict]], Optional[str]]:
    """
    Process one sample.  Returns (list_of_rows, None) on success or (None, skip_reason).
    """
    sample_id = row.get("id", "?")

    # 1. texts + char spans
    clean_text, typo_text, clean_char_span, typo_char_span, reason = get_texts_and_spans(
        row, cfg.context_mode
    )
    if reason is not None:
        return None, reason

    # 2. tokenize with offset mapping
    clean_enc = tokenize_with_offsets(tokenizer, clean_text)
    typo_enc = tokenize_with_offsets(tokenizer, typo_text)

    if clean_enc is None or typo_enc is None:
        return None, "tokenizer does not support offset_mapping"

    # 3. token alignment
    clean_align = align_span_to_tokens(clean_enc, clean_char_span, tokenizer)
    typo_align = align_span_to_tokens(typo_enc, typo_char_span, tokenizer)

    if clean_align is None or typo_align is None:
        return None, "alignment failed (offset_mapping unavailable)"

    if not clean_align["indices"]:
        return None, "no tokens in clean target span"
    if not typo_align["indices"]:
        return None, "no tokens in typo target span"

    # 4. forward pass
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    clean_inputs = {k: v.to(device) for k, v in clean_enc["inputs"].items()}
    typo_inputs = {k: v.to(device) for k, v in typo_enc["inputs"].items()}

    try:
        with torch.inference_mode():
            clean_out = model(**clean_inputs, output_hidden_states=True)
            typo_out = model(**typo_inputs, output_hidden_states=True)
    except torch.cuda.OutOfMemoryError:
        msg = (
            f"[OOM] Sample {sample_id} caused OOM. "
            "Try reducing --batch_size to 1 or use a machine with more VRAM."
        )
        print(msg, file=sys.stderr)
        return None, "OOM"
    except Exception as e:
        return None, f"forward pass error: {e}"

    clean_hs = clean_out.hidden_states   # tuple[(1, seq_len, hidden_dim)]
    typo_hs = typo_out.hidden_states

    if clean_hs is None or typo_hs is None:
        return None, "model returned no hidden_states"

    # 5. layer-wise gap computation
    shared_meta = {
        "id": row.get("id"),
        "split": row.get("split"),
        "model_name": cfg.model_name,
        "model_type": cfg.model_type,
        "category_id": row.get("category_id"),
        "subcategory_ko": row.get("subcategory_ko"),
        "subcategory_en": row.get("subcategory_en"),
        "error_rule": row.get("error_rule"),
        "num_layers": num_layers,
        "clean_target": row.get("clean_target"),
        "typo_target": row.get("typo_target"),
        "clean_text": clean_text,
        "typo_text": typo_text,
        "clean_seq_len": clean_align["seq_len"],
        "typo_seq_len": typo_align["seq_len"],
        "seq_len_delta": typo_align["seq_len"] - clean_align["seq_len"],
        "clean_span_token_count": len(clean_align["indices"]),
        "typo_span_token_count": len(typo_align["indices"]),
        "span_token_count_delta": len(typo_align["indices"]) - len(clean_align["indices"]),
        "clean_span_tokens": json.dumps(clean_align["tokens"], ensure_ascii=False),
        "typo_span_tokens": json.dumps(typo_align["tokens"], ensure_ascii=False),
        "clean_span_token_ids": json.dumps(clean_align["token_ids"]),
        "typo_span_token_ids": json.dumps(typo_align["token_ids"]),
    }

    rows: List[Dict] = []

    clean_offset = clean_enc["offset_mapping"][0].tolist()
    typo_offset = typo_enc["offset_mapping"][0].tolist()
    clean_input_ids = clean_enc["input_ids"][0].tolist()
    typo_input_ids = typo_enc["input_ids"][0].tolist()

    non_span_pairs = _find_non_span_pairs(
        clean_input_ids, typo_input_ids,
        clean_align["indices"], typo_align["indices"],
        clean_offset, typo_offset,
        n_pairs=6,
    )

    for layer_idx, (c_layer, t_layer) in enumerate(zip(clean_hs, typo_hs)):
        # move to CPU immediately to free GPU memory
        c_hs = c_layer[0].float().cpu()   # (seq_len, hidden_dim)
        t_hs = t_layer[0].float().cpu()
        del c_layer, t_layer

        # baseline gaps computed once per layer on clean hidden states
        baseline_gap, span_context_gap = _compute_baseline_gaps(
            c_hs, clean_align["indices"], clean_offset
        )

        # cross-sentence non-span gap: same non-span tokens in clean vs typo
        cross_non_span_gap = _compute_cross_non_span_gap(c_hs, t_hs, non_span_pairs)

        for rep_type in cfg.representation_types:
            c_vec = get_representation(c_hs, clean_align, rep_type)
            t_vec = get_representation(t_hs, typo_align, rep_type)

            if c_vec is None or t_vec is None:
                continue

            cos_sim, gap = cosine_gap(c_vec, t_vec)

            post_fallback = (
                clean_align.get("post_fallback", False) or typo_align.get("post_fallback", False)
            ) if rep_type == "post_span" else False

            relative_gap = (gap / baseline_gap) if (baseline_gap and baseline_gap > 0) else None

            row_dict = {
                **shared_meta,
                "layer_idx": layer_idx,
                "representation_type": rep_type,
                "gap": gap,
                "cosine_similarity": cos_sim,
                "post_span_fallback": post_fallback,
                "baseline_gap": baseline_gap,
                "span_context_gap": span_context_gap,
                "relative_gap": relative_gap,
                "cross_non_span_gap": cross_non_span_gap,
                "cross_non_span_pair_count": len(non_span_pairs),
            }
            rows.append(row_dict)

    return rows, None


# ─── experiment entry point ───────────────────────────────────────────────────

def run_experiment(cfg: ExpConfig) -> None:
    print(f"\n{'='*60}")
    print(f"Experiment 3.2: Embedding Gap Analysis")
    print(f"  model      : {cfg.model_name}")
    print(f"  model_type : {cfg.model_type}")
    print(f"  context    : {cfg.context_mode}")
    print(f"  categories : {cfg.category_ids}")
    print(f"  output_dir : {cfg.output_dir}")
    print(f"{'='*60}\n")

    # ── setup output directories ──────────────────────────────────────────────
    os.makedirs(cfg.output_dir, exist_ok=True)
    plots_dir = os.path.join(cfg.output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # ── load data ─────────────────────────────────────────────────────────────
    df = load_data(cfg.data_path, cfg.category_ids, cfg.max_samples_per_category, cfg.seed)
    if len(df) == 0:
        print("[ERROR] No samples after filtering.", file=sys.stderr)
        sys.exit(1)

    # ── load model ────────────────────────────────────────────────────────────
    tokenizer, model, num_layers = load_model(cfg)

    # ── process samples ───────────────────────────────────────────────────────
    all_rows: List[Dict] = []
    skipped: List[Dict] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Samples"):
        result_rows, skip_reason = _process_sample(row, tokenizer, model, cfg, num_layers)

        if skip_reason is not None:
            skipped.append({
                "id": row.get("id"),
                "category_id": row.get("category_id"),
                "subcategory_ko": row.get("subcategory_ko"),
                "clean_target": row.get("clean_target"),
                "typo_target": row.get("typo_target"),
                "skip_reason": skip_reason,
            })
        else:
            all_rows.extend(result_rows)

    print(f"\n[run] Processed {len(df)} samples | skipped={len(skipped)} | rows={len(all_rows)}")

    # ── save skipped ──────────────────────────────────────────────────────────
    skipped_path = os.path.join(cfg.output_dir, "skipped_samples.csv")
    pd.DataFrame(skipped).to_csv(skipped_path, index=False)
    if skipped:
        print(f"[run] Skipped {len(skipped)} samples → {skipped_path}")

    if not all_rows:
        print("[ERROR] All samples were skipped. Nothing to save.", file=sys.stderr)
        sys.exit(1)

    # ── save layerwise_gaps ───────────────────────────────────────────────────
    gaps_df = pd.DataFrame(all_rows)

    parquet_path = os.path.join(cfg.output_dir, "layerwise_gaps.parquet")
    csv_path = os.path.join(cfg.output_dir, "layerwise_gaps.csv")
    gaps_df.to_parquet(parquet_path, index=False)
    gaps_df.to_csv(csv_path, index=False)
    print(f"[run] Saved layerwise_gaps: {parquet_path}")

    # ── summaries and plots ───────────────────────────────────────────────────
    from .summarize import create_all_summaries
    from .plots import create_all_plots

    create_all_summaries(gaps_df, cfg.output_dir, num_layers)
    create_all_plots(gaps_df, cfg.output_dir, num_layers)

    print(f"\n[run] Done. Results in: {cfg.output_dir}")
