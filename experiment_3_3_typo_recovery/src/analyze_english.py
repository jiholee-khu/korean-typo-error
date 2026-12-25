"""후속 3(영어) 분석.  python -m src.analyze_english
→ outputs/english_tests.csv, english_recovery.csv, english_retrieval.csv, english_retrieval_tests.csv, plots/fig6, fig7"""
import argparse
import os

import numpy as np
import pandas as pd

from .analyze import B, holm
from .analyze_lexicality import C, MODELS, ratios, summary, verdict

CS = ["nonword1", "unrel_typo", "neighbor_split", "unrelated_split"]      # 실제 단어도 오타와 같은 자리에서 쪼갠 비교
KO, EN = "outputs/lexicality", "outputs/english"
# 식별 지표: (입력 조건, 1순위로 나온 단어)
R = {"original (in context)": ("nonword1", "is_clean"),
     "other word, same distance": ("nonword1", "is_neighbor"),
     "original (out of context)": ("unrel_typo", "is_unrelated"),
     "correct spelling, split (out of context)": ("neighbor_split", "is_neighbor")}


def boot(root, m, seed, C=C):
    X = pd.read_csv(f"{root}/{m}/behavior.csv").pivot(index="id", columns="cond", values="kl")[C]
    assert not X.isna().any().any()
    n = len(X)
    W = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=B)
    return X, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=EN)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    ms = [m for m in MODELS if os.path.exists(f"{a.root}/{m}/behavior.csv")]
    tests, rec, dl, ds, ret, rt = [], [], {}, {}, [], []
    f = lambda s: np.subtract(*ratios(s))
    for m in ms:
        X, W = boot(a.root, m, 8)                                   # 같은 seed → 모델 간 같은 재표집
        ids, X = X.index, X.to_numpy()
        (rn, rr), (bn, br) = ratios(X.sum(0)), ratios(W @ X)
        dl[m] = (rn - rr, bn - br)
        add = lambda test, est, bs: tests.append({"test": test, "model": m, "n": len(ids), **summary(est, bs)})
        add("primary", *dl[m])
        Xs = boot(a.root, m, 8, CS)[0].loc[ids].to_numpy()
        ds[m] = (f(Xs.sum(0)), f(W @ Xs))
        add("primary, split words", *ds[m])
        for c, o, b in (("nonword1", rn, bn), ("neighbor", rr, br), ("neighbor_split", ratios(Xs.sum(0))[1], ratios(W @ Xs)[1])):
            rec.append({"model": m, "cond": c, "overlap_benefit": o, "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})
        for tag, Y in (("", X), (", split words", Xs)):
            d = (Y[:, 1] - Y[:, 0]) - (Y[:, 3] - Y[:, 2])
            add("robust: additive KL" + tag, d.mean(), W @ d / len(d))
            lr = np.log(Y[:, 2] / Y[:, 3]) - np.log(Y[:, 0] / Y[:, 1])
            add("robust: mean log ratio" + tag, lr.mean(), W @ lr / len(lr))
        J = pd.read_csv(f"{a.root}/{m}/pair_js.csv")
        J = pd.concat([J, J.rename(columns={"a": "b", "b": "a"})]).set_index(["a", "b", "id"]).js
        g = lambda x, y: J[x, y].reindex(ids).to_numpy()
        ch, den = (g("nonword1", "neighbor") - g("nonword1", "clean")) - (g("unrel_typo", "neighbor") - g("unrel_typo", "clean")), g("nonword1", "neighbor")
        add("secondary: context choice / JS(typo, neighbour)", ch.sum() / den.sum(), (W @ ch) / (W @ den))
        # 한국어(후속 2)와 비교: 단어 표본이 서로 독립이므로 부트스트랩도 따로 한다
        Xk, Wk = boot(KO, m, 9)
        Xk = Xk.to_numpy()
        add("secondary: delta English - Korean", dl[m][0] - f(Xk.sum(0)), dl[m][1] - f(Wk @ Xk))
        add("secondary: delta English (split) - Korean", ds[m][0] - f(Xk.sum(0)), ds[m][1] - f(Wk @ Xk))

        L = pd.read_parquet(f"{a.root}/{m}/retrieval.parquet")
        ever = {}
        for k, (c, t) in R.items():
            P = L[L.cond == c].pivot(index="id", columns="layer", values=t)
            ever[k] = P.max(axis=1)                                  # 어느 레이어에서든 1순위로 나온 적이 있는가 (레이어를 고르지 않는다)
            ret += [{"model": m, "measure": k, "layer": l, "rate": v, "n": len(P)} for l, v in P.mean().items()]
        E = pd.DataFrame(ever).to_numpy(float)
        w = np.random.default_rng(10).multinomial(len(E), np.full(len(E), 1 / len(E)), size=B) / len(E)
        bs, o = w @ E, E.mean(0)
        for i, k in enumerate(R):
            rt.append({"measure": k, "model": m, "n": len(E), **summary(o[i], bs[:, i])})
        rt.append({"measure": "context gain: in - out of context", "model": m, "n": len(E), **summary(o[0] - o[2], bs[:, 0] - bs[:, 2])})
        rt.append({"measure": "in context - other word", "model": m, "n": len(E), **summary(o[0] - o[1], bs[:, 0] - bs[:, 1])})
    for fam in ("Qwen3", "Kanana"):
        q = sorted((m for m in ms if MODELS[m][0] == fam), key=lambda m: MODELS[m][1])
        if len(q) == 2:
            tests.append({"test": "secondary: size (large - small)", "model": fam, "n": len(ids),
                          **summary(dl[q[1]][0] - dl[q[0]][0], dl[q[1]][1] - dl[q[0]][1])})
    t = pd.DataFrame(tests)
    for k in ("primary", "primary, split words"):
        pr = t.test == k
        t.loc[pr, "p_holm"] = holm(t.loc[pr, "p"].to_numpy())
        t.loc[pr, "verdict"] = t[pr].apply(verdict, axis=1)
    t.to_csv(f"{a.out}/english_tests.csv", index=False, float_format="%.4g")
    r, rt, ret = pd.DataFrame(rec), pd.DataFrame(rt), pd.DataFrame(ret)
    r.to_csv(f"{a.out}/english_recovery.csv", index=False, float_format="%.4g")
    rt.to_csv(f"{a.out}/english_retrieval_tests.csv", index=False, float_format="%.4g")
    ret.to_csv(f"{a.out}/english_retrieval.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    for x in (t.sort_values("test"), r, rt.sort_values("measure")):
        print(x.round(3).to_string(index=False), "\n")
    print(ret.pivot_table(index="measure", columns="model", values="rate", aggfunc="max").round(3))

    figs(r, ret, ms, f"{a.out}/plots")


def figs(r, ret, ms, plots):
    from .analyze_lexicality import NAMES
    from .explore import INK, MUTED, grid, plt
    # fig6: 겹침 이득, 한국어(후속 2) 옆에 영어
    ko = pd.read_csv("outputs/lexicality_recovery.csv")
    rows = (("nonword1", "#00b894", "Typo (non-word)"), ("neighbor", "#f2a600", "Real word"),
            ("neighbor_split", "#257de0", "Real word, cut into pieces like the typo"))
    f, axes = plt.subplots(1, 2, figsize=(7.4, .72 * len(ms) + .9), sharey=True, sharex=True)
    y = np.arange(len(ms))[::-1]
    for ax, d0, title in ((axes[0], ko, "Korean"), (axes[1], r, "English")):
        cs = [c for c in rows if c[0] in set(d0.cond)]
        for k, (c, col, lab) in enumerate(cs):
            d, yy = d0[d0.cond == c].set_index("model").loc[ms], y + .24 * ((len(cs) - 1) / 2 - k)
            ax.hlines(yy, d.lo, d.hi, color=col, lw=2)
            ax.plot(d.overlap_benefit, yy, "o", ms=6, color=col, mec="white", mew=1, label=lab)
            for v, h, q in zip(d.overlap_benefit, d.hi, yy):
                ax.annotate(f"{v:.2f}", (h, q), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
        ax.axvline(0, color=MUTED, lw=.8)
        ax.set_yticks(y, [NAMES[m] for m in ms])
        ax.set_ylim(-.6, len(ms) - .4)
        ax.set_title(title)
        grid(ax, "x")
    f.supxlabel("Benefit of overlapping with the original word: 1 - KL(overlapping) / KL(non-overlapping), 95% CI",
                fontsize=8, color=MUTED, y=-.06)
    f.legend(*axes[1].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .97), ncol=3, frameon=False, fontsize=8)
    f.savefig(f"{plots}/fig6_english.png")
    plt.close(f)

    # fig7: 레이어별 식별률
    lines = (("correct spelling, split (out of context)", "#257de0", "Correct word cut into pieces -> itself"),
             ("original (in context)", "#00b894", "Typo -> original word (fits the context)"),
             ("original (out of context)", "#8a8a8a", "Typo -> original word (does not fit the context)"),
             ("other word, same distance", "#f2a600", "Typo -> another word, also one letter away"))
    f, axes = plt.subplots(1, len(ms), figsize=(2.5 * len(ms) + .6, 2.5), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), ms):
        for k, col, lab in lines:
            d = ret[(ret.model == m) & (ret.measure == k)].sort_values("layer")
            ax.plot(d.layer, 100 * d.rate, color=col, lw=2, label=lab)
        ax.set_title(NAMES[m])
        ax.set_ylim(0)
        ax.set_xlabel("Layer")
        grid(ax, "y")
    np.atleast_1d(axes)[0].set_ylabel("Nearest token in the\nwhole vocabulary (% of words)")
    f.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .98), ncol=2,
             frameon=False, fontsize=8)
    f.savefig(f"{plots}/fig7_retrieval.png")
    plt.close(f)


if __name__ == "__main__":
    main()
