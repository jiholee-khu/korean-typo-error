"""후속 2(뜻을 통제한 이웃 단어) 분석.  python -m src.analyze_lexicality
→ outputs/lexicality_tests.csv, lexicality_recovery.csv, lexicality_gaps.csv, plots/fig5_lexicality.png"""
import argparse
import os

import numpy as np
import pandas as pd

from .analyze import B, holm

MODELS = {"qwen3_1_7b_base": ("Qwen3", 1.7), "qwen3_8b_base": ("Qwen3", 8), "kanana_2_1b": ("Kanana", 2.1),
          "kanana_8b": ("Kanana", 8)}
NAMES = {"qwen3_1_7b_base": "Qwen3-1.7B", "qwen3_8b_base": "Qwen3-8B", "kanana_2_1b": "Kanana-2.1B", "kanana_8b": "Kanana-8B"}
SESOI = .10
C = ["nonword1", "unrel_typo", "neighbor", "unrelated"]


def ratios(s):
    """합 [..., 4] → (비단어의 겹침 이득, 실제 단어의 겹침 이득)"""
    return 1 - s[..., 0] / s[..., 1], 1 - s[..., 2] / s[..., 3]


def summary(obs, bs):
    p = 2 * min(np.sum(bs <= 0) + 1, np.sum(bs >= 0) + 1) / (len(bs) + 1)
    q = np.percentile(bs, [2.5, 97.5, 5, 95])
    return {"est": obs, "lo": q[0], "hi": q[1], "lo90": q[2], "hi90": q[3], "p": min(1, p)}


def verdict(r):
    if r["p_holm"] < .05:
        return "typo-specific benefit" if r["est"] > 0 else "reverse"
    return "practically absent" if r["hi90"] < SESOI else "undecided"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/lexicality")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    ms = [m for m in MODELS if os.path.exists(f"{a.root}/{m}/behavior.csv")]
    K = {m: pd.read_csv(f"{a.root}/{m}/behavior.csv").pivot(index="id", columns="cond", values="kl")[C] for m in ms}
    ids = K[ms[0]].index
    assert all(K[m].index.equals(ids) and not K[m].isna().any().any() for m in ms)
    W = np.random.default_rng(4).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=B)   # 모델 간 같은 재표집
    tests, rec, delta = [], [], {}
    for m in ms:
        X = K[m].to_numpy()
        (rn, rr), (bn, br) = ratios(X.sum(0)), ratios(W @ X)
        delta[m] = (rn - rr, bn - br)
        tests.append({"test": "primary", "model": m, **summary(rn - rr, bn - br)})
        for c, o, b in (("nonword1", rn, bn), ("neighbor", rr, br)):
            rec.append({"model": m, "cond": c, "overlap_benefit": o, "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})
        add = (X[:, 1] - X[:, 0]) - (X[:, 3] - X[:, 2])
        tests.append({"test": "robust: additive KL", "model": m, **summary(add.mean(), W @ add / len(add))})
        lr = np.log(X[:, 2] / X[:, 3]) - np.log(X[:, 0] / X[:, 1])
        tests.append({"test": "robust: mean log ratio", "model": m, **summary(lr.mean(), W @ lr / len(lr))})
        J = pd.read_csv(f"{a.root}/{m}/pair_js.csv")
        J = pd.concat([J, J.rename(columns={"a": "b", "b": "a"})]).set_index(["a", "b", "id"]).js
        g = lambda x, y: J[x, y].reindex(ids).to_numpy()
        ch = (g("nonword1", "neighbor") - g("nonword1", "clean")) - (g("unrel_typo", "neighbor") - g("unrel_typo", "clean"))
        tests.append({"test": "secondary: context choice", "model": m, **summary(ch.mean(), W @ ch / len(ch))})
    for fam in ("Qwen3", "Kanana"):
        f = sorted((m for m in ms if MODELS[m][0] == fam), key=lambda m: MODELS[m][1])
        if len(f) == 2:
            tests.append({"test": "secondary: size (large - small)", "model": fam,
                          **summary(delta[f[1]][0] - delta[f[0]][0], delta[f[1]][1] - delta[f[0]][1])})
    t = pd.DataFrame(tests)
    pr = t.test == "primary"
    t.loc[pr, "p_holm"] = holm(t.loc[pr, "p"].to_numpy())
    t.loc[pr, "verdict"] = t[pr].apply(verdict, axis=1)
    t["n"] = len(ids)
    t.to_csv(f"{a.out}/lexicality_tests.csv", index=False, float_format="%.4g")
    r = pd.DataFrame(rec)
    r.to_csv(f"{a.out}/lexicality_recovery.csv", index=False, float_format="%.4g")
    print(t.round(4).to_string(index=False))
    print(r.round(3).to_string(index=False))

    gaps = []
    for m in ms:
        g = pd.read_parquet(f"{a.root}/{m}/sentence_gaps.parquet")
        gaps.append(g[g.cond != "clean"].groupby(["cond", "layer"]).gap.mean().reset_index().assign(model=m))
    pd.concat(gaps).to_csv(f"{a.out}/lexicality_gaps.csv", index=False, float_format="%.5g")
    fig(r, t[pr], ms, f"{a.out}/plots/fig5_lexicality.png")


def fig(r, t, ms, path):
    from .explore import INK, MUTED, grid, plt
    f, ax = plt.subplots(figsize=(5.4, .62 * len(ms) + 1))
    y = np.arange(len(ms))[::-1]
    for k, (c, col, lab) in enumerate((("nonword1", "#00b894", "Typo (non-word)"), ("neighbor", "#f2a600", "Real word, 1 jamo"))):
        d = r[r.cond == c].set_index("model").loc[ms]
        yy = y + (.15 if k == 0 else -.15)
        ax.hlines(yy, d.lo, d.hi, color=col, lw=2)
        ax.plot(d.overlap_benefit, yy, "o", ms=6, color=col, mec="white", mew=1, label=lab)
        for v, h, q in zip(d.overlap_benefit, d.hi, yy):
            ax.annotate(f"{v:.2f}", (h, q), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
    ax.axvline(0, color=MUTED, lw=.8)
    ax.set_yticks(y, [NAMES[m] for m in ms])
    ax.set_ylim(-.6, len(ms) - .4)
    ax.set_xlabel("Benefit of overlapping with the original word\n1 - KL(overlapping) / KL(non-overlapping), 95% CI", fontsize=8)
    grid(ax, "x")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False, fontsize=8)
    f.savefig(path)
    plt.close(f)


if __name__ == "__main__":
    main()
