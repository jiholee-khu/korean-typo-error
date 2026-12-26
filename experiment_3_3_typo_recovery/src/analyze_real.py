"""후속 4(실제 오타) 분석.  python -m src.analyze_real
→ outputs/real_tests.csv, real_recovery.csv, real_by_type.csv, plots/fig7_real.png"""
import argparse
import os

import numpy as np
import pandas as pd

from .analyze import B, holm
from .analyze_lexicality import C, MODELS, NAMES, summary
from .model_utils import load_items

COND = ["real", "synth", "garble"]
MARGIN = .10
LANG = {"ko": "Korean", "en": "English"}
# 이웃 단어 비교(후속 2, 3): 자극 파일, 결과 폴더, 조건, '첫 자리' 표시
NB = {"ko": ("data/stimuli_lexicality.jsonl", "outputs/lexicality", C, lambda s: tuple(s) == (0, 0)),
      "en": ("data/stimuli_english.jsonl", "outputs/english", ["nonword1", "unrel_typo", "neighbor_split", "unrelated_split"], lambda s: s[0] == 0)}


def weights(n, seed):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=B)


def verdict(r):
    if r["lo90"] > -MARGIN and r["hi90"] < MARGIN:
        return "equivalent"
    if r["p_holm"] < .05:
        return "real typos hurt more" if r["est"] > 0 else "real typos hurt less"
    return "undecided"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/real")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    tests, rec, kinds = [], [], []
    for lang in LANG:
        it = pd.DataFrame(load_items(f"data/stimuli_real_{lang}.jsonl")).set_index("id")
        prof = pd.read_csv(f"outputs/real_typo_profile_{lang}.csv")
        p_first = (prof.key == 0).mean()                                     # 실제 오타에서 첫 키를 틀린 비율
        path, root, cs, is_first = NB[lang]
        first = {i["id"]: is_first(i["slot1"]) for i in load_items(path)}
        for m in MODELS:
            f = f"{a.root}/{lang}/{m}/behavior.csv"
            if not os.path.exists(f):
                continue
            K = pd.read_csv(f).pivot(index="id", columns="cond", values="kl")[COND]
            assert not K.isna().any().any()
            s, X, W = it.loc[K.index], K.to_numpy(), weights(len(K), 14)
            add = lambda test, est, bs, n=len(K): tests.append({"lang": lang, "test": test, "model": m, "n": n, **summary(est, bs)})
            rel = lambda Z, w: (Z[:, 0].sum() / Z[:, 1].sum() - 1, (w @ Z[:, 0]) / (w @ Z[:, 1]) - 1)
            R = rel(X, W)
            add("primary: KL(real) / KL(synthetic) - 1", *R)
            lr = np.log(X[:, 0] / X[:, 1])
            add("robust: mean log ratio", lr.mean(), W @ lr / len(lr))
            for lab, q in (("own sentence only", s.own_context.to_numpy(bool)), ("substitutions only", (s.kind == "substitution").to_numpy())):
                add(f"robust: {lab}", *rel(X[q], weights(q.sum(), 15)), n=int(q.sum()))
            for j, c in enumerate(COND[:2]):
                b = 1 - (W @ X[:, j]) / (W @ X[:, 2])
                rec.append({"lang": lang, "model": m, "cond": c, "benefit": 1 - X[:, j].sum() / X[:, 2].sum(),
                            "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})
            for k, d in s.groupby("kind"):
                Z = K.loc[d.index].to_numpy()
                kinds.append({"lang": lang, "model": m, "kind": k, "n": len(d), **summary(*rel(Z, weights(len(d), 16)))})

            # 실제 오타로 환산한 고유 이득: 이웃 비교를 실제 위치 비율로 가중하고, 오타 쪽 KL에 real/synth 비를 곱한다
            N = pd.read_csv(f"{root}/{m}/behavior.csv").pivot(index="id", columns="cond", values="kl")[cs]
            g = np.array([first[i] for i in N.index])
            n1, n0 = N[g].to_numpy(), N[~g].to_numpy()
            mix = lambda u, v: p_first * u + (1 - p_first) * v
            tot = (mix(n1.mean(0), n0.mean(0)), mix(weights(len(n1), 17) @ n1 / len(n1), weights(len(n0), 18) @ n0 / len(n0)))
            d = lambda t, r: t[..., 2] / t[..., 3] - (1 + r) * t[..., 0] / t[..., 1]
            add("derived: typo-specific benefit, real positions", d(tot[0], 0), d(tot[1], 0), n=len(N))
            add("derived: typo-specific benefit, real positions and real typos", d(tot[0], R[0]), d(tot[1], R[1]), n=len(N))
    t = pd.DataFrame(tests)
    for lang in LANG:
        q = (t.lang == lang) & t.test.str.startswith("primary")
        if q.any():
            t.loc[q, "p_holm"] = holm(t.loc[q, "p"].to_numpy())
            t.loc[q, "verdict"] = t[q].apply(verdict, axis=1)
    r, k = pd.DataFrame(rec), pd.DataFrame(kinds)
    t.to_csv(f"{a.out}/real_tests.csv", index=False, float_format="%.4g")
    r.to_csv(f"{a.out}/real_recovery.csv", index=False, float_format="%.4g")
    k.to_csv(f"{a.out}/real_by_type.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 220)
    for x in (t.sort_values(["test", "lang"]), r, k):
        print(x.round(3).to_string(index=False), "\n")
    fig(r, f"{a.out}/plots")


def fig(r, plots):
    from .explore import INK, MUTED, grid, plt
    ms = [m for m in MODELS if m in set(r.model)]
    f, axes = plt.subplots(1, 2, figsize=(7.4, .6 * len(ms) + .9), sharey=True, sharex=True)
    y = np.arange(len(ms))[::-1]
    for ax, (lang, title) in zip(axes, LANG.items()):
        for c, col, lab, dy in (("real", "#00b894", "Typo made by a person", .13), ("synth", "#f2a600", "Synthetic typo in the same place", -.13)):
            d = r[(r.lang == lang) & (r.cond == c)].set_index("model").loc[ms]
            ax.hlines(y + dy, d.lo, d.hi, color=col, lw=2)
            ax.plot(d.benefit, y + dy, "o", ms=6, color=col, mec="white", mew=1, label=lab)
            for v, h, q in zip(d.benefit, d.hi, y + dy):
                ax.annotate(f"{v:.2f}", (h, q), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
        ax.set_yticks(y, [NAMES[m] for m in ms])
        ax.set_ylim(-.6, len(ms) - .4)
        ax.set_xlim(.55, .93)
        ax.set_xticks([.6, .7, .8, .9])
        ax.set_title(title)
        grid(ax, "x")
    f.supxlabel("Benefit over a scrambled word: 1 - KL(typo) / KL(scrambled), 95% CI", fontsize=8, color=MUTED, y=-.06)
    f.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .97), ncol=2, frameon=False, fontsize=8)
    os.makedirs(plots, exist_ok=True)
    f.savefig(f"{plots}/fig7_real.png")
    plt.close(f)


if __name__ == "__main__":
    main()
