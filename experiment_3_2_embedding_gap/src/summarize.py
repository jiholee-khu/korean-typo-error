"""Create summary CSV files from layerwise_gaps DataFrame."""
import os
from typing import List
import pandas as pd


_REP_TYPES = ["span_mean", "span_last", "post_span"]


def _safe_q(q: float):
    return lambda x: x.quantile(q)


def create_sample_summary(gaps_df: pd.DataFrame, output_dir: str, num_layers: int) -> pd.DataFrame:
    """One row per sample; gap at embedding / mid / last layer for each representation type."""
    mid_layer = num_layers // 2
    last_layer = num_layers  # embedding=0, transformer layers=1..N

    meta_cols = [
        "id", "split", "category_id", "subcategory_ko", "error_rule", "model_name",
        "seq_len_delta", "span_token_count_delta",
    ]

    records: List[dict] = []

    for sample_id, grp in gaps_df.groupby("id"):
        rec = {c: grp[c].iloc[0] for c in meta_cols if c in grp.columns}

        for rep in _REP_TYPES:
            rep_grp = grp[grp["representation_type"] == rep]

            def _get_gap(layer_idx: int):
                row = rep_grp[rep_grp["layer_idx"] == layer_idx]["gap"]
                return float(row.iloc[0]) if len(row) > 0 else None

            emb = _get_gap(0)
            mid = _get_gap(mid_layer)
            last = _get_gap(last_layer)

            rec[f"gap_embedding_{rep}"] = emb
            rec[f"gap_mid_{rep}"] = mid
            rec[f"gap_last_{rep}"] = last
            rec[f"convergence_{rep}"] = (
                (emb - last) if (emb is not None and last is not None) else None
            )

        records.append(rec)

    df = pd.DataFrame(records)
    path = os.path.join(output_dir, "sample_summary.csv")
    df.to_csv(path, index=False)
    print(f"[summary] sample_summary → {path} ({len(df)} rows)")
    return df


def create_category_layer_summary(gaps_df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """Aggregated stats per (category_id, subcategory_ko, representation_type, layer_idx)."""
    group_cols = ["category_id", "subcategory_ko", "subcategory_en", "representation_type", "layer_idx"]

    agg_dict = {
        "n": ("gap", "count"),
        "mean_gap": ("gap", "mean"),
        "std_gap": ("gap", "std"),
        "median_gap": ("gap", "median"),
        "q1_gap": ("gap", _safe_q(0.25)),
        "q3_gap": ("gap", _safe_q(0.75)),
        "mean_cosine_similarity": ("cosine_similarity", "mean"),
        "mean_seq_len_delta": ("seq_len_delta", "mean"),
        "mean_span_token_count_delta": ("span_token_count_delta", "mean"),
    }

    if "baseline_gap" in gaps_df.columns:
        agg_dict["mean_baseline_gap"] = ("baseline_gap", "mean")
        agg_dict["mean_span_context_gap"] = ("span_context_gap", "mean")
        agg_dict["mean_relative_gap"] = ("relative_gap", "mean")

    if "cross_non_span_gap" in gaps_df.columns:
        agg_dict["mean_cross_non_span_gap"] = ("cross_non_span_gap", "mean")
        agg_dict["mean_cross_non_span_pair_count"] = ("cross_non_span_pair_count", "mean")

    agg = gaps_df.groupby(group_cols).agg(**agg_dict).reset_index()

    path = os.path.join(output_dir, "category_layer_summary.csv")
    agg.to_csv(path, index=False)
    print(f"[summary] category_layer_summary → {path} ({len(agg)} rows)")
    return agg


def create_last_layer_summary(gaps_df: pd.DataFrame, output_dir: str, num_layers: int) -> pd.DataFrame:
    """Same aggregation but only for the last transformer layer."""
    last_layer = num_layers
    last_df = gaps_df[gaps_df["layer_idx"] == last_layer].copy()

    if len(last_df) == 0:
        # Fallback: use max layer_idx present
        last_layer = int(gaps_df["layer_idx"].max())
        last_df = gaps_df[gaps_df["layer_idx"] == last_layer].copy()

    group_cols = ["category_id", "subcategory_ko", "subcategory_en", "representation_type"]

    agg = (
        last_df.groupby(group_cols)
        .agg(
            n=("gap", "count"),
            mean_gap=("gap", "mean"),
            std_gap=("gap", "std"),
            median_gap=("gap", "median"),
            q1_gap=("gap", _safe_q(0.25)),
            q3_gap=("gap", _safe_q(0.75)),
            mean_cosine_similarity=("cosine_similarity", "mean"),
            mean_seq_len_delta=("seq_len_delta", "mean"),
            mean_span_token_count_delta=("span_token_count_delta", "mean"),
        )
        .reset_index()
    )
    agg["layer_idx"] = last_layer

    path = os.path.join(output_dir, "category_summary_last_layer.csv")
    agg.to_csv(path, index=False)
    print(f"[summary] category_summary_last_layer → {path} ({len(agg)} rows)")
    return agg


def create_all_summaries(gaps_df: pd.DataFrame, output_dir: str, num_layers: int) -> None:
    create_sample_summary(gaps_df, output_dir, num_layers)
    create_category_layer_summary(gaps_df, output_dir)
    create_last_layer_summary(gaps_df, output_dir, num_layers)
