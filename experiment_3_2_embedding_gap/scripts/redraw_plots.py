"""Redraw outputs/<model>/plots and plots_advanced from the committed CSVs, without re-running the experiment.

Usage (from experiment_3_2_embedding_gap/): python scripts/redraw_plots.py [out_root]
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.plots import create_all_plots
from src.plots_advanced import generate_all_advanced_plots

COLS = ["id", "category_id", "subcategory_ko", "representation_type", "layer_idx", "gap", "span_token_count_delta"]


def rebuild(model_dir: str):
    """layerwise_gaps is not in the repo: layer means come from category_layer_summary, last-layer samples from sample_summary."""
    layers = pd.read_csv(f"{model_dir}/category_layer_summary.csv").rename(columns={"mean_gap": "gap"})
    last = int(layers.layer_idx.max())
    samples = pd.read_csv(f"{model_dir}/sample_summary.csv").rename(columns={"gap_last_span_mean": "gap"})
    samples = samples.assign(representation_type="span_mean", layer_idx=last)
    drop = (layers.representation_type == "span_mean") & (layers.layer_idx == last)
    layers["span_token_count_delta"] = float("nan")
    layers["id"] = None
    return pd.concat([layers.loc[~drop, COLS], samples[COLS]], ignore_index=True), last


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "outputs"
    for m in ("qwen3_1_7b", "klue_roberta_base"):
        gaps, num_layers = rebuild(f"outputs/{m}")
        create_all_plots(gaps, f"{out}/{m}", num_layers)
        sample_df, layer_df, tok_df, attn_df = (pd.read_csv(f"outputs/{m}/{f}.csv") for f in (
            "sample_summary", "category_layer_summary", "tokenizer_analysis", "attention_summary"))
        generate_all_advanced_plots(gaps, sample_df, layer_df, tok_df, f"{out}/{m}/plots_advanced", num_layers, attn_df)
