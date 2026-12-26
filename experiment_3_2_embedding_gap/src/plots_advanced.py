"""Publication-quality LLM-style figures for Experiment 3.2.

All matplotlib — no seaborn.
Common figure types used in representation analysis papers:
  - Layer × Category gap heatmap
  - Confidence-interval band trajectories
  - Convergence delta heatmap (layer-to-layer gap drop)
  - Violin distribution at last layer
  - Tokenizer multi-panel
  - Attention entropy heatmap (if attention data available)
"""
import os
import json
import warnings
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
from matplotlib.patches import Patch

# ─── style & category helpers ─────────────────────────────────────────────────

CAT_EN = {
    "자모 교란":          "Jamo (C1)",
    "음운 변동":          "Phonol (C2)",
    "시각적 유사/오타자":   "Visual (C3)",
    "구어체 축약":        "Colloquial (C4)",
    "음성인식/자동생성 오류": "ASR (C5)",
}
CATS_KO = ["자모 교란", "음운 변동", "시각적 유사/오타자", "구어체 축약", "음성인식/자동생성 오류"]
MODEL_LABELS = {"klue/roberta-base": "KLUE-RoBERTa"}
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def _setup():
    warnings.filterwarnings("ignore", "Glyph.*missing from font")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.framealpha": 0.85,
        "figure.dpi": 150,
    })


def _label(ko: str) -> str:
    return CAT_EN.get(ko, ko)


def _title(text: str, model_name: str) -> str:
    """Append the model name to a figure title."""
    label = MODEL_LABELS.get(model_name, model_name.split("/")[-1])
    return f"{text}  ({label})" if label else text


def _save(fig, path: str):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_adv] {os.path.basename(path)} saved")


# ─── 1. Layer × Category heatmap ─────────────────────────────────────────────

def plot_heatmap_layer_category(
    layer_df: pd.DataFrame,
    output_dir: str,
    rep_type: str = "span_mean",
    num_layers: int = 28,
) -> None:
    _setup()
    sub = layer_df[layer_df["representation_type"] == rep_type].copy()
    cats = [c for c in CATS_KO if c in sub["subcategory_ko"].unique()]

    matrix = np.full((len(cats), num_layers + 1), np.nan)
    for i, cat in enumerate(cats):
        cat_data = sub[sub["subcategory_ko"] == cat].set_index("layer_idx")["mean_gap"]
        for l in range(num_layers + 1):
            if l in cat_data.index:
                matrix[i, l] = cat_data[l]

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd",
                   vmin=0, vmax=np.nanmax(matrix))

    # Axes
    ax.set_xticks(range(0, num_layers + 1, 4))
    ax.set_xticklabels(range(0, num_layers + 1, 4))
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([_label(c) for c in cats])
    ax.set_xlabel(f"Layer index  (0 = embedding, 1–{num_layers} = transformer)")
    ax.set_title(f"Layer-wise Embedding Gap Heatmap  [{rep_type}]")
    ax.grid(False)

    # Key-layer vertical markers
    for kl, kl_label in [(0, "emb"), (num_layers // 2, "mid"), (num_layers, "last")]:
        ax.axvline(kl, color="white", linewidth=1.5, alpha=0.6)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Mean gap (1 − cos)", fontsize=9)

    # Annotate max value cell
    row_i, col_i = np.unravel_index(np.nanargmax(matrix), matrix.shape)
    ax.text(col_i, row_i, f"{matrix[row_i, col_i]:.3f}",
            ha="center", va="center", fontsize=7, color="white", fontweight="bold")

    fig.tight_layout()
    _save(fig, os.path.join(output_dir, f"heatmap_gap_layer_category_{rep_type}.png"))


# ─── 2. Gap trajectory with CI bands ─────────────────────────────────────────

def plot_gap_trajectory_ci(
    layer_df: pd.DataFrame,
    output_dir: str,
    rep_types: Optional[List[str]] = None,
    num_layers: int = 28,
    model_name: str = "",
) -> None:
    _setup()
    if rep_types is None:
        rep_types = ["span_mean", "span_last", "post_span"]

    fig, axes = plt.subplots(1, len(rep_types), figsize=(5 * len(rep_types), 5), sharey=False)
    if len(rep_types) == 1:
        axes = [axes]

    for ax, rep in zip(axes, rep_types):
        sub = layer_df[layer_df["representation_type"] == rep]
        cats = [c for c in CATS_KO if c in sub["subcategory_ko"].unique()]

        for i, cat in enumerate(cats):
            cat_data = sub[sub["subcategory_ko"] == cat].sort_values("layer_idx")
            layers = cat_data["layer_idx"].values
            mean = cat_data["mean_gap"].values
            std = cat_data["std_gap"].fillna(0).values

            ax.plot(layers, mean, color=PALETTE[i], linewidth=1.8,
                    label=_label(cat), zorder=3)
            ax.fill_between(layers, mean - std, mean + std,
                            color=PALETTE[i], alpha=0.15, zorder=2)

        for kl in [0, num_layers // 2, num_layers]:
            ax.axvline(kl, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)

        ax.set_xlabel("Layer index")
        ax.set_ylabel("Mean gap ± std")
        ax.set_title(rep)
        if rep == rep_types[0]:
            ax.legend(loc="upper right", framealpha=0.85)

    fig.suptitle(_title("Layer-wise Gap Trajectory with Std Band", model_name), y=1.01, fontsize=13)
    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "gap_trajectory_ci.png"))


# ─── 3. Convergence delta heatmap (Δgap per layer) ──────────────────────────

def plot_convergence_delta_heatmap(
    layer_df: pd.DataFrame,
    output_dir: str,
    rep_type: str = "span_mean",
    num_layers: int = 28,
) -> None:
    _setup()
    sub = layer_df[layer_df["representation_type"] == rep_type].copy()
    cats = [c for c in CATS_KO if c in sub["subcategory_ko"].unique()]

    # Δgap[l] = gap[l] - gap[l-1]
    delta_matrix = np.full((len(cats), num_layers), np.nan)
    for i, cat in enumerate(cats):
        cat_data = sub[sub["subcategory_ko"] == cat].set_index("layer_idx")["mean_gap"]
        for l in range(1, num_layers + 1):
            if l in cat_data.index and (l - 1) in cat_data.index:
                delta_matrix[i, l - 1] = cat_data[l] - cat_data[l - 1]

    # Diverging colormap centered at 0
    vmax = np.nanmax(np.abs(delta_matrix))
    norm = mcolors.TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(delta_matrix, aspect="auto", cmap="RdBu_r", norm=norm)

    ax.set_xticks(range(0, num_layers, 4))
    ax.set_xticklabels(range(1, num_layers + 1, 4))
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([_label(c) for c in cats])
    ax.set_xlabel("Layer  (Δgap at layer l = gap[l] − gap[l−1])")
    ax.set_title(f"Layer-to-Layer Gap Change  [{rep_type}]  (blue=drop, red=rise)")
    ax.grid(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Δ gap")

    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "convergence_delta_heatmap.png"))


# ─── 4. Violin plot at last layer ────────────────────────────────────────────

def plot_violin_last_layer(
    gaps_df: pd.DataFrame,
    output_dir: str,
    num_layers: int = 28,
) -> None:
    _setup()
    last_df = gaps_df[
        (gaps_df["layer_idx"] == num_layers) & (gaps_df["representation_type"] == "span_mean")
    ]
    cats = [c for c in CATS_KO if c in last_df["subcategory_ko"].unique()]
    data = [last_df[last_df["subcategory_ko"] == c]["gap"].values for c in cats]

    fig, ax = plt.subplots(figsize=(10, 5))
    parts = ax.violinplot(data, positions=range(len(cats)),
                          showmeans=True, showmedians=True, showextrema=False)

    for i, (pc, color) in enumerate(zip(parts["bodies"], PALETTE)):
        pc.set_facecolor(color)
        pc.set_alpha(0.6)

    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(1.5)
    parts["cmeans"].set_color("black")
    parts["cmeans"].set_linestyle("--")
    parts["cmeans"].set_linewidth(1.2)

    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([_label(c) for c in cats], rotation=15, ha="right")
    ax.set_ylabel("Gap (1 − cosine similarity)")
    ax.set_title(f"Last-Layer Gap Distribution  [span_mean, layer {num_layers}]")

    legend_handles = [Patch(facecolor=PALETTE[i], alpha=0.7, label=_label(c))
                      for i, c in enumerate(cats)]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8)

    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "gap_violin_last_layer.png"))


# ─── 5. Convergence grouped bar (emb / mid / last) ───────────────────────────

def plot_convergence_grouped_bar(
    sample_df: pd.DataFrame,
    output_dir: str,
    rep_type: str = "span_mean",
) -> None:
    _setup()
    cats = [c for c in CATS_KO if c in sample_df["subcategory_ko"].unique()]
    positions = np.arange(len(cats))
    width = 0.22

    emb_gaps = [sample_df[sample_df["subcategory_ko"] == c][f"gap_embedding_{rep_type}"].mean() for c in cats]
    mid_gaps = [sample_df[sample_df["subcategory_ko"] == c][f"gap_mid_{rep_type}"].mean() for c in cats]
    last_gaps = [sample_df[sample_df["subcategory_ko"] == c][f"gap_last_{rep_type}"].mean() for c in cats]

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(positions - width, emb_gaps, width, label="Embedding (L0)",
                color="#4C72B0", alpha=0.85)
    b2 = ax.bar(positions, mid_gaps, width, label="Mid layer",
                color="#55A868", alpha=0.85)
    b3 = ax.bar(positions + width, last_gaps, width, label="Last layer",
                color="#C44E52", alpha=0.85)

    # Convergence arrow annotations
    for i, (e, l) in enumerate(zip(emb_gaps, last_gaps)):
        ax.annotate("", xy=(positions[i] + width, l + 0.005),
                    xytext=(positions[i] - width, e + 0.005),
                    arrowprops=dict(arrowstyle="-|>", color="gray",
                                   lw=0.8, mutation_scale=10))

    ax.set_xticks(positions)
    ax.set_xticklabels([_label(c) for c in cats], rotation=15, ha="right")
    ax.set_ylabel("Mean gap")
    ax.set_title(f"Gap Convergence: Embedding → Mid → Last  [{rep_type}]")
    ax.legend()

    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "convergence_grouped_bar.png"))


# ─── 6. Tokenizer multi-panel ─────────────────────────────────────────────────

def plot_tokenizer_analysis(
    tok_df: pd.DataFrame,
    gaps_df: pd.DataFrame,
    output_dir: str,
    num_layers: int = 28,
    model_name: str = "",
) -> None:
    _setup()
    cats = [c for c in CATS_KO if c in tok_df["subcategory_ko"].unique()]

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    # ── Panel A: span_token_count_delta distribution ──────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])
    deltas = sorted(tok_df["span_token_count_delta"].dropna().unique())
    x = np.arange(len(cats))
    bar_w = 0.8 / max(len(deltas), 1)
    delta_cmap = plt.cm.coolwarm
    delta_colors = {d: delta_cmap((d - min(deltas)) / max(max(deltas) - min(deltas), 1))
                    for d in deltas}

    for j, d in enumerate(deltas):
        counts = [
            (tok_df[(tok_df["subcategory_ko"] == c) & (tok_df["span_token_count_delta"] == d)].shape[0]
             / max(tok_df[tok_df["subcategory_ko"] == c].shape[0], 1)) * 100
            for c in cats
        ]
        ax_a.bar(x + j * bar_w - bar_w * len(deltas) / 2,
                 counts, bar_w * 0.9, label=f"Δ={int(d)}", color=delta_colors[d], alpha=0.85)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([_label(c) for c in cats], rotation=20, ha="right", fontsize=8)
    ax_a.set_ylabel("% samples")
    ax_a.set_title("A. Token-count delta distribution")
    ax_a.legend(fontsize=7, loc="upper right")

    # ── Panel B: char edit dist vs token edit dist scatter ────────────────────
    ax_b = fig.add_subplot(gs[0, 1])
    for i, cat in enumerate(cats):
        sub = tok_df[tok_df["subcategory_ko"] == cat]
        # Jitter for readability
        jx = sub["char_edit_dist"] + np.random.default_rng(42).uniform(-0.15, 0.15, len(sub))
        jy = sub["token_edit_dist"] + np.random.default_rng(42).uniform(-0.08, 0.08, len(sub))
        ax_b.scatter(jx, jy, color=PALETTE[i], s=12, alpha=0.4, label=_label(cat))

    max_val = max(tok_df["char_edit_dist"].max(), tok_df["token_edit_dist"].max())
    ax_b.plot([0, max_val], [0, max_val], "k--", linewidth=0.8, alpha=0.5, label="y=x")
    ax_b.set_xlabel("Char edit distance")
    ax_b.set_ylabel("Token edit distance")
    ax_b.set_title("B. Char vs Token edit distance")
    ax_b.legend(fontsize=7)

    # ── Panel C: amplification ratio boxplot ──────────────────────────────────
    ax_c = fig.add_subplot(gs[0, 2])
    amp_data = [tok_df[tok_df["subcategory_ko"] == c]["amplification_ratio"].dropna().values
                for c in cats]
    bp = ax_c.boxplot(amp_data, patch_artist=True,
                      widths=0.55, showfliers=False)
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax_c.axhline(1.0, color="gray", linewidth=0.8, linestyle="--", alpha=0.7)
    ax_c.set_xticklabels([_label(c) for c in cats], rotation=20, ha="right", fontsize=8)
    ax_c.set_ylabel("token_edit / char_edit")
    ax_c.set_title("C. Tokenizer amplification ratio")

    # ── Panel D: token Jaccard similarity by category ─────────────────────────
    ax_d = fig.add_subplot(gs[1, 0])
    jac_data = [tok_df[tok_df["subcategory_ko"] == c]["token_jaccard"].values for c in cats]
    bpj = ax_d.boxplot(jac_data, patch_artist=True,
                       widths=0.55, showfliers=False)
    for patch, color in zip(bpj["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax_d.set_xticklabels([_label(c) for c in cats], rotation=20, ha="right", fontsize=8)
    ax_d.set_ylabel("Jaccard (0=no overlap, 1=identical)")
    ax_d.set_title("D. Span token Jaccard similarity")

    # ── Panel E: gap vs token delta scatter (last layer, span_mean) ───────────
    ax_e = fig.add_subplot(gs[1, 1])
    last_df = gaps_df[
        (gaps_df["layer_idx"] == num_layers) & (gaps_df["representation_type"] == "span_mean")
    ]
    for i, cat in enumerate(cats):
        sub = last_df[last_df["subcategory_ko"] == cat]
        jy = sub["gap"] + np.random.default_rng(42).uniform(-0.002, 0.002, len(sub))
        ax_e.scatter(sub["span_token_count_delta"], jy,
                     color=PALETTE[i], s=12, alpha=0.4, label=_label(cat))
    ax_e.axvline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)
    ax_e.set_xlabel("span_token_count_delta")
    ax_e.set_ylabel("Last-layer gap (span_mean)")
    ax_e.set_title("E. Fragmentation → last-layer gap")
    ax_e.legend(fontsize=7)

    # ── Panel F: char edit dist vs last-layer gap ─────────────────────────────
    ax_f = fig.add_subplot(gs[1, 2])
    merged = tok_df.merge(
        last_df[["id", "gap"]].rename(columns={"gap": "last_gap"}),
        on="id", how="inner"
    )
    for i, cat in enumerate(cats):
        sub = merged[merged["subcategory_ko"] == cat]
        ax_f.scatter(sub["char_edit_dist"],
                     sub["last_gap"] + np.random.default_rng(42).uniform(-0.002, 0.002, len(sub)),
                     color=PALETTE[i], s=12, alpha=0.4, label=_label(cat))
    ax_f.set_xlabel("Char edit distance")
    ax_f.set_ylabel("Last-layer gap (span_mean)")
    ax_f.set_title("F. Char-level change → hidden gap")
    ax_f.legend(fontsize=7)

    fig.suptitle(_title("Tokenizer Deep-Dive Analysis", model_name), fontsize=14, y=1.01)
    _save(fig, os.path.join(output_dir, "tokenizer_analysis_overview.png"))


# ─── 7. Attention entropy heatmap ────────────────────────────────────────────

def plot_attention_entropy_heatmap(
    attn_summary: pd.DataFrame,
    output_dir: str,
    num_layers: int = 28,
) -> None:
    _setup()
    cats = [c for c in CATS_KO if c in attn_summary["subcategory_ko"].unique()]

    matrix = np.full((len(cats), num_layers + 1), np.nan)
    for i, cat in enumerate(cats):
        sub = attn_summary[attn_summary["subcategory_ko"] == cat].set_index("layer_idx")
        for l in range(num_layers + 1):
            if l in sub.index:
                matrix[i, l] = sub.loc[l, "mean_entropy_diff"]

    vmax = np.nanmax(np.abs(matrix))
    norm = mcolors.TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", norm=norm)

    ax.set_xticks(range(0, num_layers + 1, 4))
    ax.set_xticklabels(range(0, num_layers + 1, 4))
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([_label(c) for c in cats])
    ax.set_xlabel("Layer index")
    ax.set_title("Attention Entropy Diff  (typo − clean)  [red = typo more diffuse]")
    ax.grid(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Δ entropy")

    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "attention_entropy_diff_heatmap.png"))


def plot_attention_non_span_entropy_heatmap(
    attn_summary: pd.DataFrame,
    output_dir: str,
    num_layers: int = 28,
) -> None:
    """Heatmap of non-span-only entropy diff (typo − clean), layer × category."""
    _setup()
    cats = [c for c in CATS_KO if c in attn_summary["subcategory_ko"].unique()]

    matrix = np.full((len(cats), num_layers + 1), np.nan)
    for i, cat in enumerate(cats):
        sub = attn_summary[attn_summary["subcategory_ko"] == cat].set_index("layer_idx")
        for l in range(num_layers + 1):
            if l in sub.index:
                matrix[i, l] = sub.loc[l, "mean_non_span_entropy_diff"]

    vmax = np.nanmax(np.abs(matrix))
    norm = mcolors.TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", norm=norm)

    ax.set_xticks(range(0, num_layers + 1, 4))
    ax.set_xticklabels(range(0, num_layers + 1, 4))
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([_label(c) for c in cats])
    ax.set_xlabel("Layer index")
    ax.set_title("Non-Span Entropy Diff  (typo − clean)  [red = non-span tokens more diffuse]")
    ax.grid(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Δ entropy (non-span only)")

    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "attention_non_span_entropy_heatmap.png"))


def plot_attention_non_span_behavior(
    attn_summary: pd.DataFrame,
    output_dir: str,
    num_layers: int = 28,
) -> None:
    """Line plots for non-span↔non-span and span→non-span attention diffs."""
    _setup()
    cats = [c for c in CATS_KO if c in attn_summary["subcategory_ko"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    metrics = [
        ("mean_non_span_to_non_span_diff",
         "Non-span → Non-span Attention Diff (typo − clean)"),
        ("mean_span_to_non_span_diff",
         "Span → Non-span Attention Diff (typo − clean)"),
    ]

    for ax, (metric, title) in zip(axes, metrics):
        for i, cat in enumerate(cats):
            sub = attn_summary[attn_summary["subcategory_ko"] == cat].sort_values("layer_idx")
            ax.plot(sub["layer_idx"], sub[metric],
                    color=PALETTE[i], linewidth=1.8, label=_label(cat))
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.set_xlabel("Layer index")
        ax.set_ylabel("Δ attention weight")
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.suptitle("Non-Span Region Attention Shifts Under Typo Input", fontsize=13, y=1.02)
    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "attention_non_span_behavior.png"))


def plot_attention_span_focus(
    attn_summary: pd.DataFrame,
    output_dir: str,
    num_layers: int = 28,
) -> None:
    _setup()
    cats = [c for c in CATS_KO if c in attn_summary["subcategory_ko"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, metric, title in [
        (axes[0], "mean_span_focus_diff", "Span Attention Focus Diff (typo − clean)"),
        (axes[1], "mean_post_to_span_diff", "Post→Span Attention Diff (typo − clean)"),
    ]:
        for i, cat in enumerate(cats):
            sub = attn_summary[attn_summary["subcategory_ko"] == cat].sort_values("layer_idx")
            ax.plot(sub["layer_idx"], sub[metric],
                    color=PALETTE[i], linewidth=1.8, label=_label(cat))
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.set_xlabel("Layer index")
        ax.set_ylabel("Δ attention weight")
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.suptitle("Attention Pattern Shifts Under Typo Input", fontsize=13, y=1.02)
    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "attention_span_focus_diff.png"))


# ─── 8. Gap vs Baseline comparison ───────────────────────────────────────────

def plot_gap_vs_baseline(
    layer_df: pd.DataFrame,
    output_dir: str,
    rep_type: str = "span_mean",
    num_layers: int = 28,
) -> None:
    """
    3-line plot per category:
      - clean-typo gap (existing measurement)
      - baseline_gap  (random non-span pairs in clean)
      - span_context_gap (span vs non-span in clean, no typo)
    Shows how much typos amplify beyond natural token variation.
    """
    if "mean_baseline_gap" not in layer_df.columns:
        print("[plot_adv] plot_gap_vs_baseline skipped: no baseline_gap column (re-run experiment)")
        return

    _setup()
    sub = layer_df[layer_df["representation_type"] == rep_type].copy()
    cats = [c for c in CATS_KO if c in sub["subcategory_ko"].unique()]

    n_cats = len(cats)
    ncols = min(3, n_cats)
    nrows = (n_cats + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    for idx, cat in enumerate(cats):
        ax = axes[idx // ncols][idx % ncols]
        cat_data = sub[sub["subcategory_ko"] == cat].sort_values("layer_idx")
        layers = cat_data["layer_idx"].values

        ax.plot(layers, cat_data["mean_gap"].values,
                color="#C44E52", linewidth=2.0, label="Clean-Typo gap (span)", zorder=3)
        ax.plot(layers, cat_data["mean_baseline_gap"].values,
                color="#4C72B0", linewidth=1.6, linestyle="--", label="Baseline (non-span pairs)", zorder=3)
        ax.plot(layers, cat_data["mean_span_context_gap"].values,
                color="#55A868", linewidth=1.6, linestyle=":", label="Span-Context (clean only)", zorder=3)

        if "mean_cross_non_span_gap" in cat_data.columns:
            ax.plot(layers, cat_data["mean_cross_non_span_gap"].values,
                    color="#8172B3", linewidth=1.6, linestyle="-.",
                    label="Cross non-span (clean↔typo)", zorder=3)

        # shade region where typo gap > baseline
        ax.fill_between(
            layers,
            cat_data["mean_baseline_gap"].values,
            cat_data["mean_gap"].values,
            where=cat_data["mean_gap"].values > cat_data["mean_baseline_gap"].values,
            color="#C44E52", alpha=0.12, label="_nolegend_",
        )

        for kl in [0, num_layers // 2, num_layers]:
            ax.axvline(kl, color="gray", linewidth=0.7, linestyle="--", alpha=0.4)

        ax.set_title(_label(cat), fontsize=11)
        ax.set_xlabel("Layer index")
        ax.set_ylabel("Gap (1 − cos)")
        if idx == 0:
            ax.legend(fontsize=8, loc="upper right")

    # hide unused subplots
    for idx in range(n_cats, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(
        f"Clean-Typo Gap vs Intra-Clean Baseline  [{rep_type}]\n"
        "Red shading = gap beyond natural token variation",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    _save(fig, os.path.join(output_dir, f"gap_vs_baseline_{rep_type}.png"))


def plot_relative_gap(
    layer_df: pd.DataFrame,
    output_dir: str,
    rep_type: str = "span_mean",
    num_layers: int = 28,
) -> None:
    """
    Line plot of relative_gap = clean-typo gap / baseline_gap.
    ratio=1.0 means typo gap equals natural token variation.
    """
    if "mean_relative_gap" not in layer_df.columns:
        print("[plot_adv] plot_relative_gap skipped: no relative_gap column (re-run experiment)")
        return

    _setup()
    sub = layer_df[layer_df["representation_type"] == rep_type].copy()
    cats = [c for c in CATS_KO if c in sub["subcategory_ko"].unique()]

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, cat in enumerate(cats):
        cat_data = sub[sub["subcategory_ko"] == cat].sort_values("layer_idx")
        ax.plot(cat_data["layer_idx"], cat_data["mean_relative_gap"],
                color=PALETTE[i], linewidth=1.8, label=_label(cat))

    ax.axhline(1.0, color="gray", linewidth=1.2, linestyle="--", alpha=0.8, label="Baseline (=1.0)")
    for kl in [0, num_layers // 2, num_layers]:
        ax.axvline(kl, color="gray", linewidth=0.7, linestyle=":", alpha=0.4)

    ax.set_xlabel("Layer index")
    ax.set_ylabel("Relative gap  (clean-typo / baseline)")
    ax.set_title(
        f"Typo Gap Amplification over Natural Token Variation  [{rep_type}]\n"
        "1.0 = same as baseline; >1 = typo causes extra disruption"
    )
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, os.path.join(output_dir, f"relative_gap_{rep_type}.png"))


def plot_cross_non_span_propagation(
    layer_df: pd.DataFrame,
    output_dir: str,
    rep_type: str = "span_mean",
    num_layers: int = 28,
) -> None:
    """
    Per-category trajectory of cross_non_span_gap (same non-span token in clean vs typo).
    Compared against the clean-typo span gap on a second axis style.
    Quantifies how far the typo perturbation propagates *outside* the typo word itself.
    """
    if "mean_cross_non_span_gap" not in layer_df.columns:
        print("[plot_adv] plot_cross_non_span_propagation skipped: no cross_non_span_gap column")
        return

    _setup()
    sub = layer_df[layer_df["representation_type"] == rep_type].copy()
    cats = [c for c in CATS_KO if c in sub["subcategory_ko"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # left: absolute propagation curves
    ax = axes[0]
    for i, cat in enumerate(cats):
        cat_data = sub[sub["subcategory_ko"] == cat].sort_values("layer_idx")
        ax.plot(cat_data["layer_idx"], cat_data["mean_cross_non_span_gap"],
                color=PALETTE[i], linewidth=1.8, label=_label(cat))
    for kl in [0, num_layers // 2, num_layers]:
        ax.axvline(kl, color="gray", linewidth=0.7, linestyle=":", alpha=0.4)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Cross non-span gap (1 − cos)")
    ax.set_title(f"Typo Bleed into Non-span Tokens  [{rep_type}]")
    ax.legend(fontsize=8)

    # right: ratio cross_non_span / span_typo at each layer
    ax = axes[1]
    for i, cat in enumerate(cats):
        cat_data = sub[sub["subcategory_ko"] == cat].sort_values("layer_idx")
        span_gap = cat_data["mean_gap"].values
        cross = cat_data["mean_cross_non_span_gap"].values
        ratio = np.where(span_gap > 0, cross / span_gap, np.nan)
        ax.plot(cat_data["layer_idx"], ratio,
                color=PALETTE[i], linewidth=1.6, label=_label(cat))
    ax.axhline(1.0, color="gray", linewidth=1.0, linestyle="--", alpha=0.7)
    for kl in [0, num_layers // 2, num_layers]:
        ax.axvline(kl, color="gray", linewidth=0.7, linestyle=":", alpha=0.4)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("cross_non_span / clean-typo span gap")
    ax.set_title(
        "Propagation Ratio\n"
        "1.0 = bystander shifts as much as the typo word itself"
    )

    fig.suptitle(
        "Typo Perturbation: Local vs Non-local Effect", fontsize=12, y=1.02
    )
    fig.tight_layout()
    _save(fig, os.path.join(output_dir, f"cross_non_span_propagation_{rep_type}.png"))


# ─── master call ─────────────────────────────────────────────────────────────

def generate_all_advanced_plots(
    gaps_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    layer_df: pd.DataFrame,
    tok_df: pd.DataFrame,
    output_dir: str,
    num_layers: int = 28,
    attn_summary: Optional[pd.DataFrame] = None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    model_name = str(sample_df["model_name"].iloc[0]) if "model_name" in sample_df.columns else ""

    for rep in ["span_mean", "span_last"]:
        plot_heatmap_layer_category(layer_df, output_dir, rep, num_layers)

    plot_gap_trajectory_ci(layer_df, output_dir, num_layers=num_layers, model_name=model_name)
    plot_convergence_delta_heatmap(layer_df, output_dir, num_layers=num_layers)
    plot_violin_last_layer(gaps_df, output_dir, num_layers)
    plot_convergence_grouped_bar(sample_df, output_dir)
    plot_tokenizer_analysis(tok_df, gaps_df, output_dir, num_layers, model_name)

    if attn_summary is not None and len(attn_summary) > 0:
        plot_attention_entropy_heatmap(attn_summary, output_dir, num_layers)
        plot_attention_span_focus(attn_summary, output_dir, num_layers)
        plot_attention_non_span_entropy_heatmap(attn_summary, output_dir, num_layers)
        plot_attention_non_span_behavior(attn_summary, output_dir, num_layers)

    for rep in ["span_mean", "span_last"]:
        plot_gap_vs_baseline(layer_df, output_dir, rep, num_layers)
        plot_relative_gap(layer_df, output_dir, rep, num_layers)
        plot_cross_non_span_propagation(layer_df, output_dir, rep, num_layers)
