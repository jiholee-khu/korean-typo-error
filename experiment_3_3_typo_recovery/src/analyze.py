"""확인적 검정·요약표·그림 생성.  python -m src.analyze"""
import argparse
import json
import os

import numpy as np
import pandas as pd

LMS = ["qwen3_0_6b", "qwen3_1_7b", "kanana_2_1b"]
TESTS = [("H1", "nonword1", "unrel_typo"), ("H2", "nonword1", "neighbor"),
         ("H3", "phono", "phono_ctrl"), ("H4", "resplit", "nonword1")]
B = 10_000


def boot(x: np.ndarray, rng) -> np.ndarray:
    """x: (단어, k) → (B, k) 부트스트랩 합."""
    n = len(x)
    w = rng.multinomial(n, np.full(n, 1 / n), size=B)
    return w @ x


def paired(a, b, rng):
    """평균차 a-b, 95% CI, 양측 부트스트랩 p, 대응 효과크기 dz, a<b인 단어 비율."""
    d = a - b
    bs = boot(d[:, None], rng)[:, 0] / len(d)
    p = 2 * min((np.sum(bs <= 0) + 1) / (B + 1), (np.sum(bs >= 0) + 1) / (B + 1))
    return dict(diff=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=min(p, 1.0),
                dz=d.mean() / d.std(ddof=1), frac_lower=(d < 0).mean(), n=len(d))


def holm(ps):
    ps = np.asarray(ps)
    order, out, m = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        m = max(m, min(1.0, ps[i] * (len(ps) - k)))
        out[i] = m
    return out


def behavior(root, rng, metric="kl"):
    tests, conds = [], []
    for m in LMS:
        path = f"{root}/{m}/behavior.csv"
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        W = df.pivot(index="id", columns="cond", values=metric)
        res = []
        for h, a, b in TESTS:
            x = W[[a, b]].dropna()
            res.append({"model": m, "test": h, "a": a, "b": b, **paired(x[a].to_numpy(), x[b].to_numpy(), rng)})
        for r, p in zip(res, holm([r["p"] for r in res])):
            r["p_holm"] = p
        tests += res
        for c in W.columns.drop("clean"):
            x = W[[c, "unrel_typo"]].dropna().to_numpy()
            s = boot(x, rng)
            R = 1 - s[:, 0] / s[:, 1]
            sub = df[df.cond == c]
            conds.append({"model": m, "cond": c, "n": len(x), "kl": x[:, 0].mean(),
                          "recovery": 1 - x[:, 0].sum() / x[:, 1].sum(),
                          "rec_lo": np.percentile(R, 2.5), "rec_hi": np.percentile(R, 97.5),
                          "dnll": sub.dnll.mean(), "n_span": sub.n_span.mean(), "token_jaccard": sub.token_jaccard.mean()})
    return pd.DataFrame(tests), pd.DataFrame(conds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    t, c = behavior(a.root, rng)
    t.to_csv(f"{a.root}/confirmatory_tests.csv", index=False, float_format="%.5g")
    c.to_csv(f"{a.root}/recovery_by_condition.csv", index=False, float_format="%.5g")
    print(t.round(4).to_string(index=False))
    print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
