"""후속 5(헷갈리는 글자로 바뀐 실제 단어) 분석.  python -m src.analyze_confusable
→ outputs/confusable_tests.csv, confusable_recovery.csv, plots/fig8_confusable.png"""
import argparse
import os

import numpy as np
import pandas as pd

from .analyze import B, holm
from .analyze_lexicality import MODELS, NAMES, summary, verdict
from .analyze_real import MARGIN
from .model_utils import load_items

COND = ["similar", "random", "unrelated"]


def cluster_weights(cl, seed):
    """단어 묶음(제목→재목, 재목→제목) 단위 재표집 → (B, 쌍 수) 가중치"""
    code, u = pd.factorize(cl)
    w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    return w[:, code]


def stats(t, w):
    """t, w: typo 쪽과 word 쪽의 KL 합 [..., (similar, random, unrelated)]"""
    b = lambda x: 1 - x[..., :2] / x[..., 2:]
    d = b(t) - b(w)
    return {"delta_similar": d[..., 0], "delta_random": d[..., 1], "interaction": d[..., 0] - d[..., 1],
            "similarity_typo": t[..., 0] / t[..., 1] - 1, "similarity_word": w[..., 0] / w[..., 1] - 1}


def similarity_verdict(r):
    if r["lo90"] > -MARGIN and r["hi90"] < MARGIN:
        return "no difference"
    if r["p_holm"] < .05:
        return "similar letters hurt less" if r["est"] < 0 else "similar letters hurt more"
    return "undecided"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stimuli", default="data/stimuli_confusable.jsonl")
    ap.add_argument("--root", default="outputs/confusable")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    it = pd.DataFrame(load_items(a.stimuli)).set_index("id")
    P = it[it.side == "word"].set_index("pair")
    vowel = P.slot1.map(lambda s: s[1] == 1)
    G = {"sound alike": P.kind == "sound", "neighbouring key": P.kind == "key", "sound alike, vowels": (P.kind == "sound") & vowel,
         "sound alike, consonants": (P.kind == "sound") & ~vowel, "first letter": P.slot1.map(lambda s: list(s) == [0, 0]),
         "later letters": P.slot1.map(lambda s: list(s) != [0, 0])}
    tests, rec = [], []
    for m in MODELS:
        f = f"{a.root}/{m}/behavior.csv"
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, keep_default_na=False, na_values=[""])
        K, N = (d.pivot(index="id", columns="cond", values=v) for v in ("kl", "n_span"))
        side = lambda D, s: D.loc[[p + s for p in P.index], COND].to_numpy()
        T, W = side(K, "t"), side(K, "w")
        assert not np.isnan(T).any() and not np.isnan(W).any()

        def run(q, seed):
            q = np.asarray(q)
            w = cluster_weights(P.cluster[q], seed)
            return stats(T[q].sum(0), W[q].sum(0)), stats(w @ T[q], w @ W[q]), w

        add = lambda test, est, bs, n: tests.append({"test": test, "model": m, "n": int(n), **summary(est, bs)})
        o, b, w = run(np.ones(len(P), bool), 24)
        for k, lab in (("delta_similar", "H9: typo - real word, similar letter"), ("similarity_typo", "H10: KL(similar) / KL(random) - 1, typos"),
                       ("similarity_word", "secondary: KL(similar) / KL(random) - 1, real words"), ("delta_random", "secondary: typo - real word, random letter"),
                       ("interaction", "secondary: H9 minus the same with a random letter")):
            add(lab, o[k], b[k], len(P))
        for s, X in (("typo", T), ("word", W)):
            for j, c in enumerate(COND[:2]):
                bb = 1 - (w @ X[:, j]) / (w @ X[:, 2])
                rec.append({"model": m, "side": s, "cond": c, "benefit": 1 - X[:, j].sum() / X[:, 2].sum(), "lo": np.percentile(bb, 2.5),
                            "hi": np.percentile(bb, 97.5), "kl": X[:, j].mean(), "kl_unrelated": X[:, 2].mean()})
        lt, lw = np.log(T), np.log(W)
        for lab, v in (("robust H9: mean log ratio", (lw[:, 0] - lw[:, 2]) - (lt[:, 0] - lt[:, 2])), ("robust H9: additive KL", (T[:, 2] - T[:, 0]) - (W[:, 2] - W[:, 0])),
                       ("robust H10: mean log ratio", lt[:, 0] - lt[:, 1])):
            add(lab, v.mean(), w @ v / w.sum(1), len(P))
        same = (side(N, "t")[:, 0] == side(N, "w")[:, 0])
        for g, q in {**G, "same number of tokens on both sides": same}.items():
            o, b, _ = run(q, 25)
            for k in ("delta_similar", "similarity_typo", "similarity_word"):
                add(f"{g}: {k}", o[k], b[k], np.sum(q))
    t = pd.DataFrame(tests)
    for h, v in (("H9", verdict), ("H10", similarity_verdict)):
        q = t.test.str.startswith(h + ":")
        t.loc[q, "p_holm"] = holm(t.loc[q, "p"].to_numpy())
        t.loc[q, "verdict"] = t[q].apply(v, axis=1)
    t.to_csv(f"{a.out}/confusable_tests.csv", index=False, float_format="%.4g")
    r = pd.DataFrame(rec)
    r.to_csv(f"{a.out}/confusable_recovery.csv", index=False, float_format="%.4g")
    print(t[t.p_holm.notna()].round(4).to_string(index=False))
    t["ci"] = [f"{x:+.2f} [{y:+.2f},{z:+.2f}]" for x, y, z in zip(t.est, t.lo, t.hi)]
    print(t.pivot(index="test", columns="model", values="ci").reindex(t.test.unique())[[m for m in MODELS if m in set(t.model)]].to_string())
    print(r.round(3).to_string(index=False))
    fig(r, f"{a.out}/plots/fig8_confusable.png")


def fig(r, path):
    from .explore import INK, grid, plt
    ms = [m for m in MODELS if m in set(r.model)]
    f, axes = plt.subplots(1, 2, figsize=(7.6, .62 * len(ms) + 1.1), sharey=True, sharex=True)
    y = np.arange(len(ms))[::-1]
    for ax, c, ttl in zip(axes, COND, ("Letter that people confuse", "Random letter")):
        for s, col, lab, dy in (("typo", "#00b894", "Typo (non-word)", .15), ("word", "#f2a600", "Real word", -.15)):
            d = r[(r.side == s) & (r.cond == c)].set_index("model").loc[ms]
            ax.hlines(y + dy, d.lo, d.hi, color=col, lw=2)
            ax.plot(d.benefit, y + dy, "o", ms=6, color=col, mec="white", mew=1, label=lab)
            for v, h, q in zip(d.benefit, d.hi, y + dy):
                ax.annotate(f"{v:.2f}", (h, q), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
        ax.set_yticks(y, [NAMES[m] for m in ms])
        ax.set_ylim(-.6, len(ms) - .4)
        ax.set_title(ttl, loc="left", fontsize=9, fontweight="bold")
        ax.axvline(0, color="#999999", lw=.8)
        grid(ax, "x")
    f.supxlabel("Benefit of overlapping with the original word: 1 - KL(changed word) / KL(unrelated), 95% CI", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    f.legend(h, l, loc="lower center", bbox_to_anchor=(.5, .99), ncol=2, frameon=False, fontsize=8)
    f.savefig(path, bbox_inches="tight")
    plt.close(f)


if __name__ == "__main__":
    main()
