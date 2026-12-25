"""Matplotlib plots for Experiment 3.2 results. No seaborn."""
import os
from typing import List, Optional
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


KOREAN_FONTS = ["NanumGothic", "Malgun Gothic", "Apple SD Gothic Neo", "AppleGothic", "Noto Sans CJK KR", "Noto Sans KR"]


def _use_korean_font() -> None:
    """Category names are Korean; matplotlib's default font has no Hangul and draws empty boxes."""
    manager = font_manager.fontManager
    if not any(f.name in KOREAN_FONTS for f in manager.ttflist):
        # matplotlib caches the font list, so a font installed after the first run has to be added by hand
        for path in set(font_manager.findSystemFonts()) - {f.fname for f in manager.ttflist}:
            try:
                manager.addfont(path)
            except Exception:
                pass  # unreadable or unsupported font file
    installed = {f.name for f in manager.ttflist}
    found = [f for f in KOREAN_FONTS if f in installed]
    if not found:
        print("[plot] WARNING: no Korean font found, labels will be broken (Ubuntu: apt-get install fonts-nanum)")
        return
    # Hangul from the Korean font, everything else from the default one
    matplotlib.rcParams["font.family"] = ["DejaVu Sans", found[0]]


def _category_colors(categories: List):
    cmap = matplotlib.colormaps["tab10"].resampled(max(len(categories), 1))
    return {cat: cmap(i) for i, cat in enumerate(categories)}


def _layerwise_line_plot(
    gaps_df: pd.DataFrame,
    rep_type: str,
    output_path: str,
) -> None:
    """Line plot: layer_idx vs mean_gap per subcategory."""
    data = gaps_df[gaps_df["representation_type"] == rep_type].copy()
    if len(data) == 0:
        return

    categories = sorted(data["subcategory_ko"].unique())
    colors = _category_colors(categories)

    fig, ax = plt.subplots(figsize=(10, 6))

    for subcat in categories:
        sub = data[data["subcategory_ko"] == subcat]
        layer_mean = sub.groupby("layer_idx")["gap"].mean().sort_index()
        cat_id = sub["category_id"].iloc[0]
        ax.plot(
            layer_mean.index,
            layer_mean.values,
            label=f"[{cat_id}] {subcat}",
            color=colors[subcat],
            linewidth=1.5,
            marker="o",
            markersize=3,
        )

    ax.set_xlabel("Layer index (0 = embedding, 1..N = transformer layers)")
    ax.set_ylabel("Mean gap (1 - cosine similarity)")
    ax.set_title(f"Layer-wise gap — {rep_type}")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[plot] {os.path.basename(output_path)} saved")


def _last_layer_boxplot(
    gaps_df: pd.DataFrame,
    num_layers: int,
    output_path: str,
) -> None:
    """Box plot of last-layer span_mean gap per subcategory."""
    last_layer = num_layers
    data = gaps_df[
        (gaps_df["layer_idx"] == last_layer) & (gaps_df["representation_type"] == "span_mean")
    ].copy()

    if len(data) == 0:
        last_layer = int(gaps_df["layer_idx"].max())
        data = gaps_df[
            (gaps_df["layer_idx"] == last_layer) & (gaps_df["representation_type"] == "span_mean")
        ].copy()

    if len(data) == 0:
        return

    subcats = sorted(data["subcategory_ko"].unique())
    box_data = [data[data["subcategory_ko"] == sc]["gap"].values for sc in subcats]

    fig, ax = plt.subplots(figsize=(max(8, len(subcats) * 1.5), 6))
    bp = ax.boxplot(box_data, patch_artist=True)
    ax.set_xticks(range(1, len(subcats) + 1), subcats)

    colors = _category_colors(subcats)
    for patch, sc in zip(bp["boxes"], subcats):
        patch.set_facecolor(colors[sc])
        patch.set_alpha(0.7)

    ax.set_xlabel("Subcategory")
    ax.set_ylabel("Gap (1 - cosine similarity)")
    ax.set_title(f"Last-layer gap distribution (span_mean) by subcategory")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[plot] {os.path.basename(output_path)} saved")


def _fragmentation_scatter(
    gaps_df: pd.DataFrame,
    num_layers: int,
    output_path: str,
) -> None:
    """Scatter: span_token_count_delta vs last-layer span_mean gap."""
    last_layer = num_layers
    data = gaps_df[
        (gaps_df["layer_idx"] == last_layer) & (gaps_df["representation_type"] == "span_mean")
    ].copy()

    if len(data) == 0:
        last_layer = int(gaps_df["layer_idx"].max())
        data = gaps_df[
            (gaps_df["layer_idx"] == last_layer) & (gaps_df["representation_type"] == "span_mean")
        ].copy()

    if len(data) == 0:
        return

    categories = sorted(data["category_id"].unique())
    colors = _category_colors(categories)
    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

    fig, ax = plt.subplots(figsize=(9, 6))

    for i, cat_id in enumerate(categories):
        sub = data[data["category_id"] == cat_id]
        subcat_label = sub["subcategory_ko"].iloc[0] if len(sub) > 0 else str(cat_id)
        ax.scatter(
            sub["span_token_count_delta"],
            sub["gap"],
            label=f"[{cat_id}] {subcat_label}",
            color=colors[cat_id],
            marker=markers[i % len(markers)],
            alpha=0.6,
            s=40,
        )

    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("span_token_count_delta (typo − clean)")
    ax.set_ylabel("Last-layer gap — span_mean")
    ax.set_title("Tokenization fragmentation vs. embedding gap")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[plot] {os.path.basename(output_path)} saved")


def create_all_plots(gaps_df: pd.DataFrame, output_dir: str, num_layers: int) -> None:
    _use_korean_font()
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    for rep_type in ["span_mean", "span_last", "post_span"]:
        _layerwise_line_plot(
            gaps_df,
            rep_type,
            os.path.join(plots_dir, f"layerwise_{rep_type}_by_category.png"),
        )

    _last_layer_boxplot(
        gaps_df,
        num_layers,
        os.path.join(plots_dir, "last_layer_gap_boxplot_by_category.png"),
    )

    _fragmentation_scatter(
        gaps_df,
        num_layers,
        os.path.join(plots_dir, "fragmentation_vs_last_gap_span_mean.png"),
    )
