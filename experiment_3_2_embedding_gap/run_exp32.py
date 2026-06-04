#!/usr/bin/env python3
"""
Experiment 3.2: Embedding Gap Analysis — entry point.

Usage:
    python run_exp32.py --config configs/exp32_qwen.yaml \\
        --data_path data/korean_typo_synthetic_8cat_4000.jsonl
"""
import os
import sys
import argparse

# ── Set HF cache BEFORE any HF / transformers import ──────────────────────────
# Pre-parse --cache_dir from sys.argv so we honour user overrides immediately.
_DEFAULT_CACHE = "/home/jiholee/workspace2/huggingface_cache"
_cache_dir = _DEFAULT_CACHE
for _i, _arg in enumerate(sys.argv):
    if _arg == "--cache_dir" and _i + 1 < len(sys.argv):
        _cache_dir = sys.argv[_i + 1]
        break

os.environ["HF_HOME"] = _cache_dir
os.environ["HF_HUB_CACHE"] = os.path.join(_cache_dir, "hub")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ── project imports (safe to import transformers transitively now) ─────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import build_config    # noqa: E402
from src.runner import run_experiment  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Experiment 3.2: Embedding Gap Analysis (Intra-Token Error)"
    )
    p.add_argument("--config", type=str, required=True,
                   help="Path to YAML config (e.g. configs/exp32_qwen.yaml)")
    p.add_argument("--data_path", type=str, default=None,
                   help="Path to dataset (.csv / .jsonl / .xlsx)")
    p.add_argument("--model_name", type=str, default=None)
    p.add_argument("--model_type", type=str, default=None,
                   choices=["causal_lm", "encoder"])
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--category_ids", type=str, default=None,
                   help="Comma-separated category IDs (e.g. 1,2,3,4,5)")
    p.add_argument("--max_samples_per_category", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--context_mode", type=str, default=None,
                   choices=["sentence", "strong_sentence", "target_only"])
    p.add_argument("--cache_dir", type=str, default=None,
                   help="HuggingFace cache directory")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = build_config(args)

    # Ensure env vars match whatever cache_dir ended up in config
    os.environ["HF_HOME"] = cfg.cache_dir
    os.environ["HF_HUB_CACHE"] = os.path.join(cfg.cache_dir, "hub")

    run_experiment(cfg)


if __name__ == "__main__":
    main()
