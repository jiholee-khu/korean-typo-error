"""Load and filter the Korean typo synthetic dataset.

Supports .csv, .jsonl, and .xlsx automatically based on file extension.
"""
import sys
import json
import pandas as pd
from typing import List, Optional

REQUIRED_COLUMNS = [
    "id", "split", "primary_experiment",
    "super_category_ko", "super_category_en",
    "category_id", "subcategory_ko", "subcategory_en",
    "error_rule", "clean_target", "typo_target",
    "clean_sentence", "typo_sentence",
    "strong_clean_sentence", "strong_typo_sentence",
    "clean_span_start", "clean_span_end",
    "typo_span_start", "typo_span_end",
]


def _read_file(path: str) -> pd.DataFrame:
    if path.endswith(".jsonl"):
        records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return pd.DataFrame(records)
    elif path.endswith(".xlsx") or path.endswith(".xls"):
        return pd.read_excel(path)
    elif path.endswith(".csv"):
        return pd.read_csv(path)
    else:
        # Try CSV as fallback
        return pd.read_csv(path)


def load_data(
    data_path: str,
    category_ids: List[int],
    max_samples_per_category: Optional[int],
    seed: int = 42,
) -> pd.DataFrame:
    try:
        df = _read_file(data_path)
    except FileNotFoundError:
        print(f"[ERROR] Dataset not found: {data_path}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Failed to read dataset {data_path}: {e}", file=sys.stderr)
        sys.exit(1)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        print(f"[ERROR] Missing columns in dataset: {missing}", file=sys.stderr)
        sys.exit(1)

    # Ensure numeric category_id
    df["category_id"] = pd.to_numeric(df["category_id"], errors="coerce")

    df = df[df["category_id"].isin(category_ids)].copy()
    print(f"[data] Loaded {len(df)} samples after category filter {category_ids}")

    if max_samples_per_category is not None and max_samples_per_category > 0:
        sampled_idx = []
        for _, grp in df.groupby("category_id"):
            sampled_idx.extend(
                grp.sample(min(len(grp), max_samples_per_category), random_state=seed).index.tolist()
            )
        df = df.loc[sampled_idx]
        df = df.reset_index(drop=True)
        print(f"[data] After max_samples_per_category={max_samples_per_category}: {len(df)} samples")

    return df.reset_index(drop=True)
