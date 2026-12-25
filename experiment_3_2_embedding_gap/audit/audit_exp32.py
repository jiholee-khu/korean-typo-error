#!/usr/bin/env python3
"""Exp 3.2 감사(audit): 커밋된 CSV만으로 결론이 버티는지 점검한다. 모델·원본 데이터 불필요.

  python audit/audit_exp32.py            # experiment_3_2_embedding_gap/ 에서 실행

점검 항목
  A. 독립 표본 수: 카테고리당 500행이 실제로는 몇 개의 단어/오타쌍인가
  B. 유사반복을 고려한 신뢰구간: 행 단위 vs 단어(clean_target) 클러스터 부트스트랩
  C. "convergence"가 baseline gap(anisotropy) 감소로 설명되는가
  D. post_span이 clean/typo에서 같은 토큰을 가리키는가
  E. 카테고리 효과가 토큰 단편화 통제 후에도 남는가
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODELS = ["klue_roberta_base", "qwen3_1_7b"]
B = 2000


def load(model: str):
    d = os.path.join(ROOT, "outputs", model)
    tok = pd.read_csv(f"{d}/tokenizer_analysis.csv")
    smp = pd.read_csv(f"{d}/sample_summary.csv")
    drop = [c for c in smp.columns if c in tok.columns and c != "id"]
    return tok.merge(smp.drop(columns=drop), on="id"), pd.read_csv(f"{d}/category_layer_summary.csv")


def row_ci(x: np.ndarray):
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def cluster_ci(df: pd.DataFrame, col: str, cluster: str, rng):
    g = df.groupby(cluster)[col].agg(["sum", "size"]).to_numpy(float)
    idx = rng.integers(0, len(g), (B, len(g)))
    boot = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return tuple(np.percentile(boot, [2.5, 97.5]))


def r2(X: np.ndarray, y: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(X)), X])
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - res.var() / y.var()


def main():
    rng = np.random.default_rng(0)
    out = {}
    for m in MODELS:
        d, layer = load(m)
        d["pair"] = d.clean_target + ">" + d.typo_target
        rows = []
        for c, g in d.groupby("category_id"):
            col = "gap_last_span_mean"
            rl, rh = row_ci(g[col].to_numpy())
            cl, ch = cluster_ci(g, col, "clean_target", rng)
            lay = layer[(layer.category_id == c) & (layer.representation_type == "span_mean")]
            first, last = lay.loc[lay.layer_idx.idxmin()], lay.loc[lay.layer_idx.idxmax()]
            rows.append({
                "category": f"{c} {g.subcategory_ko.iloc[0]}",
                "rows": len(g), "words": g.clean_target.nunique(), "pairs": g.pair.nunique(),
                "gap_last": g[col].mean(),
                "row_ci_halfwidth": (rh - rl) / 2, "word_ci_halfwidth": (ch - cl) / 2,
                "design_effect": ((ch - cl) / (rh - rl)) ** 2,
                "raw_reduction_pct": 100 * (1 - last.mean_gap / first.mean_gap),
                "relative_reduction_pct": 100 * (1 - last.mean_relative_gap / first.mean_relative_gap),
                "post_span_mismatch_pct": 100 * (g.gap_embedding_post_span > 0.1).mean(),
            })
        t = pd.DataFrame(rows)
        t["effective_n"] = t.rows / t.design_effect

        cat = pd.get_dummies(d.category_id, drop_first=True).to_numpy(float)
        cov = d[["char_edit_dist", "token_edit_dist", "token_jaccard", "span_token_count_delta",
                 "clean_token_count"]].to_numpy(float)
        y = d.gap_last_span_mean.to_numpy()
        pair = d.groupby("pair").gap_last_span_mean.transform("mean").to_numpy()
        fit = {
            "R2_category_only": r2(cat, y),
            "R2_tokenization_only": r2(cov, y),
            "R2_both": r2(np.column_stack([cat, cov]), y),
            "R2_pair_identity": 1 - (y - pair).var() / y.var(),
        }
        print(f"\n##### {m}")
        print(t.round(3).to_string(index=False))
        print({k: round(v, 3) for k, v in fit.items()})
        t.to_csv(os.path.join(ROOT, "audit", f"audit_{m}.csv"), index=False)
        out[m] = fit
    with open(os.path.join(ROOT, "audit", "variance_explained.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
