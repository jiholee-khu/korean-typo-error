#!/usr/bin/env python3
"""
Post-hoc analysis for Experiment 3.2: advanced plots, tokenizer deep-dive, attention.

Loads existing results (no need to re-run the full experiment).

Usage:
    python run_analysis.py \
        --output_dir outputs/qwen3_1_7b \
        --data_path data/korean_typo_synthetic_8cat_4000.jsonl \
        --config configs/exp32_qwen.yaml

    # With attention analysis (requires GPU, loads model again):
    python run_analysis.py \
        --output_dir outputs/qwen3_1_7b \
        --data_path data/korean_typo_synthetic_8cat_4000.jsonl \
        --config configs/exp32_qwen.yaml \
        --run_attention \
        --attention_samples_per_category 20
"""
import os
import sys
import argparse

# ── HF cache before any import ────────────────────────────────────────────────
_DEFAULT_CACHE = "/home/jiholee/workspace2/huggingface_cache"
_cache = _DEFAULT_CACHE
for _i, _a in enumerate(sys.argv):
    if _a == "--cache_dir" and _i + 1 < len(sys.argv):
        _cache = sys.argv[_i + 1]
        break
os.environ["HF_HOME"] = _cache
os.environ["HF_HUB_CACHE"] = os.path.join(_cache, "hub")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from src.config import build_config
from src.tokenizer_analysis import run_tokenizer_analysis
from src.plots_advanced import generate_all_advanced_plots


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 3.2 post-hoc analysis")
    p.add_argument("--output_dir", type=str, required=True,
                   help="Directory with layerwise_gaps.parquet etc.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--run_attention", action="store_true",
                   help="Run attention analysis (requires GPU, loads model)")
    p.add_argument("--attention_samples_per_category", type=int, default=20)
    p.add_argument("--cache_dir", type=str, default=None)
    p.add_argument("--plots_subdir", type=str, default="plots_advanced",
                   help="Subdirectory under output_dir for advanced plots")
    # Forwarded but not required for plot-only runs
    p.add_argument("--model_name", type=str, default=None)
    p.add_argument("--model_type", type=str, default=None)
    p.add_argument("--category_ids", type=str, default=None)
    p.add_argument("--max_samples_per_category", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--context_mode", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = build_config(args)

    out = args.output_dir
    adv_plots_dir = os.path.join(out, args.plots_subdir)
    os.makedirs(adv_plots_dir, exist_ok=True)

    # ── Load existing results ─────────────────────────────────────────────────
    parquet_path = os.path.join(out, "layerwise_gaps.parquet")
    sample_path = os.path.join(out, "sample_summary.csv")
    layer_path = os.path.join(out, "category_layer_summary.csv")

    for p in [parquet_path, sample_path, layer_path]:
        if not os.path.exists(p):
            print(f"[ERROR] Missing required file: {p}", file=sys.stderr)
            print("Run the main experiment first: python run_exp32.py ...", file=sys.stderr)
            sys.exit(1)

    print("[analysis] Loading results...")
    gaps_df = pd.read_parquet(parquet_path)
    sample_df = pd.read_csv(sample_path)
    layer_df = pd.read_csv(layer_path)

    num_layers = int(gaps_df["num_layers"].iloc[0])
    has_baseline = "baseline_gap" in gaps_df.columns
    print(f"[analysis] Loaded {len(gaps_df):,} gap rows | num_layers={num_layers} | baseline_gap={'yes' if has_baseline else 'no (re-run exp to get it)'}")

    # ── Tokenizer analysis ────────────────────────────────────────────────────
    print("\n[analysis] Running tokenizer analysis...")
    tok_df = run_tokenizer_analysis(gaps_df, out)

    print("\n--- Tokenizer Summary ---")
    tok_summary = pd.read_csv(os.path.join(out, "tokenizer_analysis_summary.csv"))
    pd.set_option("display.float_format", "{:.3f}".format)
    pd.set_option("display.width", 140)
    print(tok_summary[[
        "subcategory_ko", "mean_char_edit", "mean_token_edit",
        "mean_jaccard", "mean_amplification",
        "pct_delta_0", "pct_delta_pos", "pct_delta_neg"
    ]].to_string(index=False))

    # ── Attention analysis (optional) ─────────────────────────────────────────
    attn_summary = None
    if args.run_attention:
        print("\n[analysis] Running attention analysis...")
        from src.attention_analysis import run_attention_analysis
        attn_summary = run_attention_analysis(
            cfg, gaps_df, args.attention_samples_per_category, out
        )
        if attn_summary is not None:
            print("\n--- Attention Summary (last layer) ---")
            last_attn = attn_summary[attn_summary["layer_idx"] == num_layers]
            print(last_attn[[
                "subcategory_ko", "mean_entropy_diff",
                "mean_span_focus_diff", "mean_post_to_span_diff",
                "mean_non_span_entropy_diff",
                "mean_non_span_to_non_span_diff",
                "mean_span_to_non_span_diff",
            ]].sort_values("mean_entropy_diff", ascending=False).to_string(index=False))
        else:
            print("[analysis] Attention analysis returned no data (model may use FlashAttention).")

    # ── Advanced plots ────────────────────────────────────────────────────────
    print(f"\n[analysis] Generating advanced plots → {adv_plots_dir}")
    generate_all_advanced_plots(
        gaps_df=gaps_df,
        sample_df=sample_df,
        layer_df=layer_df,
        tok_df=tok_df,
        output_dir=adv_plots_dir,
        num_layers=num_layers,
        attn_summary=attn_summary,
    )

    print(f"\n[analysis] Done. Advanced plots in: {adv_plots_dir}")


if __name__ == "__main__":
    main()
