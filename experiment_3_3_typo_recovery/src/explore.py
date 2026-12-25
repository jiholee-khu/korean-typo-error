"""탐색적 분석과 그림.  python -m src.explore   (확인적 검정은 src.analyze)"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analyze import B, LMS, boot, paired
from .model_utils import load_items

NAMES = {"qwen3_0_6b": "Qwen3-0.6B", "qwen3_1_7b": "Qwen3-1.7B", "kanana_2_1b": "Kanana-1.5-2.1B",
         "klue_roberta_base": "KLUE-RoBERTa (encoder)"}
C = {"phono": "#257de0", "phono_ctrl": "#f47230", "nonword1": "#00b894", "neighbor": "#f2a600", "unrelated": "#8a8a8a"}
LABEL = {"resplit": "Clean, re-tokenized", "phono": "Phonetic spelling", "phono_ctrl": "Random jamo (matched to phonetic)",
         "nonword1": "Non-word, 1 jamo", "neighbor": "Real word, 1 jamo", "keyb": "Adjacent key, 1 jamo",
         "split": "Jamo split", "unrelated": "Unrelated word", "unrel_typo": "Typo of unrelated word"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "figure.dpi": 200, "savefig.bbox": "tight"})


def grid(ax, axis):
    ax.grid(axis=axis, color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fig_recovery(root, plots):
    c = pd.read_csv(f"{root}/recovery_by_condition.csv")
    order = ["resplit", "split", "keyb", "nonword1", "phono", "phono_ctrl", "neighbor", "unrelated"]
    ms = [m for m in LMS if m in set(c.model)]
    fig, axes = plt.subplots(1, len(ms), figsize=(3 * len(ms) + 1.6, 3), sharey=True, sharex=True, squeeze=False)
    for ax, m in zip(axes[0], ms):
        d = c[c.model == m].set_index("cond").reindex(order)
        y = np.arange(len(order))[::-1]
        ax.axvline(0, color=MUTED, lw=.8)
        ax.hlines(y, d.rec_lo, d.rec_hi, color=C["phono"], lw=2)
        ax.plot(d.recovery, y, "o", ms=6, color=C["phono"], mec="white", mew=1)
        for yy, (_, r) in zip(y, d.iterrows()):
            ax.annotate(f"{r.recovery:.2f}", (r.recovery, yy), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7, color=INK,
                        bbox={"fc": "white", "ec": "none", "pad": .6})
        ax.set_yticks(y, [LABEL[o] for o in order])
        ax.set_ylim(-.6, len(order) - .3)
        ax.set_title(NAMES[m])
        grid(ax, "x")
    fig.supxlabel("Recovery = 1 - KL(condition) / KL(typo of unrelated word); bars: 95% bootstrap CI over words",
                  fontsize=8, color=MUTED, y=-.04)
    fig.savefig(f"{plots}/fig1_recovery.png")
    plt.close(fig)


def layer_table(root, rng):
    out, tests = [], []
    for m in LMS + ["klue_roberta_base"]:
        p = f"{root}/{m}/lexicon.parquet"
        if not os.path.exists(p):
            continue
        d = pd.read_parquet(p)
        for (l, c), g in d.groupby(["layer", "cond"]):
            out.append({"model": m, "layer": l, "cond": c, "hit": g.hit.mean(), "hit_se": g.hit.sem(),
                        "cos_centered": g.cos_centered.mean(), "gap_raw": 1 - g.cos_raw.mean()})
        for met in ("hit", "cos_raw", "cos_centered"):
            W = d.pivot(index=["id", "layer"], columns="cond", values=met)
            for a, b in (("nonword1", "neighbor"), ("phono", "phono_ctrl")):
                X = (W[a] - W[b]).unstack("layer").to_numpy()
                obs = X.mean(0)
                bs = boot(X, rng) / len(X)
                # 레이어 전체에 대한 동시 신뢰대 (max-|t| 부트스트랩)
                se = bs.std(0) + 1e-9
                crit = np.percentile(np.abs((bs - obs) / se).max(1), 95)
                tests += [{"model": m, "metric": met, "a": a, "b": b, "layer": l, "diff": obs[l],
                           "sim_lo": obs[l] - crit * se[l], "sim_hi": obs[l] + crit * se[l]} for l in range(len(obs))]
    out, tests = pd.DataFrame(out), pd.DataFrame(tests)
    if not len(out):
        return out, tests
    out.to_csv(f"{root}/lexicon_by_layer.csv", index=False, float_format="%.5g")
    tests.to_csv(f"{root}/lexicon_contrasts.csv", index=False, float_format="%.5g")
    return out, tests


def fig_layers(t, col, ylabel, path, conds):
    ms = list(dict.fromkeys(t.model))
    fig, axes = plt.subplots(1, len(ms), figsize=(2.9 * len(ms), 2.7), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], ms):
        for c in conds:
            g = t[(t.model == m) & (t.cond == c)]
            ax.plot(g.layer, g[col], color=C[c], lw=2, label=LABEL[c])
        ax.set_title(NAMES[m])
        ax.set_xlabel("Layer")
        grid(ax, "y")
    axes[0, 0].set_ylabel(ylabel)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(conds), frameon=False, bbox_to_anchor=(.5, -.19), fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def patching(root, plots, rng):
    rows = []
    for m in LMS:
        p = f"{root}/{m}/patching.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d = d[d.josa_split]
        for (s, c, l), g in d.groupby(["site", "cond", "layer"]):
            x = boot(g[["kl_patched", "kl_base"]].to_numpy(), rng)
            r = 1 - x[:, 0] / x[:, 1]
            rows.append({"model": m, "site": s, "cond": c, "layer": l, "n": len(g),
                         "restoration": 1 - g.kl_patched.sum() / g.kl_base.sum(),
                         "lo": np.percentile(r, 2.5), "hi": np.percentile(r, 97.5)})
    if not rows:
        return None
    t = pd.DataFrame(rows)
    t.to_csv(f"{root}/patching_summary.csv", index=False, float_format="%.5g")
    ms = list(dict.fromkeys(t.model))
    fig, axes = plt.subplots(1, len(ms), figsize=(3 * len(ms), 2.7), sharey=True, squeeze=False)
    sites = {"noun_last": ("Noun's last token", "#257de0"), "last": ("Particle (josa) token", "#f47230")}
    for ax, m in zip(axes[0], ms):
        for s, (lab, col) in sites.items():
            g = t[(t.model == m) & (t.site == s) & (t.cond == "nonword1")]
            ax.fill_between(g.layer, g.lo, g.hi, color=col, alpha=.15, lw=0)
            ax.plot(g.layer, g.restoration, color=col, lw=2, label=lab)
        ax.axhline(0, color=MUTED, lw=.8)
        ax.set_title(NAMES[m])
        ax.set_xlabel("Patched layer")
        grid(ax, "y")
    axes[0, 0].set_ylabel("Restoration (1 = clean)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.19), fontsize=8)
    fig.savefig(f"{plots}/fig4_patching.png")
    plt.close(fig)
    return t


def gap_vs_kl(root):
    """자연 문장: 레이어 l의 raw gap이 같은 단어·조건의 KL을 예측하는가 (조건 내 Spearman).

    마지막 레이어 표현은 바로 다음 토큰의 logit을 만들므로 kl_first와의 상관은 거의 자명하다. kl_rest를 본다.
    """
    rows = []
    for m in LMS:
        p = f"{root}/{m}/sentence_gaps.parquet"
        if not os.path.exists(p):
            continue
        d = pd.read_parquet(p).merge(pd.read_csv(f"{root}/{m}/behavior.csv")[["id", "cond", "kl_first", "kl_rest"]],
                                       on=["id", "cond"])
        for (l, c), g in d[d.cond.isin(["nonword1", "phono", "phono_ctrl", "neighbor"])].groupby(["layer", "cond"]):
            rows.append({"model": m, "layer": l, "cond": c, "rho_kl_first": g.gap.corr(g.kl_first, method="spearman"),
                         "rho_kl_rest": g.gap.corr(g.kl_rest, method="spearman")})
    t = pd.DataFrame(rows)
    t.to_csv(f"{root}/gap_kl_correlation.csv", index=False, float_format="%.4g")
    return t


def h3_breakdown(root, stimuli, rng):
    items = {i["id"]: i for i in load_items(stimuli)}
    rows = []
    for m in LMS:
        p = f"{root}/{m}/behavior.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        K, T = d.pivot(index="id", columns="cond", values="kl"), d.pivot(index="id", columns="cond", values="n_span")
        groups = {"all": K.index, "same token count": K.index[T.phono == T.phono_ctrl]}
        for r in ("tensification", "liaison", "nasalization", "lateralization", "aspiration"):
            groups[r] = [i for i in K.index if items[i]["rules"] == [r]]
        for g, idx in groups.items():
            if len(idx) >= 10:
                rows.append({"model": m, "subset": g,
                             **paired(K.loc[idx, "phono"].to_numpy(), K.loc[idx, "phono_ctrl"].to_numpy(), rng)})
        # 전체 단어를 쓰되 토큰 수 차이를 회귀로 보정 (절편 = 토큰 수가 같을 때의 차이)
        y, x = (K.phono - K.phono_ctrl).to_numpy(), (T.phono - T.phono_ctrl).to_numpy(float)
        n, sy, sx, sxy, sxx = boot(np.c_[np.ones(len(x)), y, x, x * y, x * x], rng).T
        slope = (sxy / n - sx * sy / n**2) / (sxx / n - (sx / n)**2)
        bs = sy / n - slope * sx / n
        rows.append({"model": m, "subset": "token count regressed out", "diff": np.polyfit(x, y, 1)[1],
                     "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                     "p": min(1, 2 * min((np.sum(bs <= 0) + 1), (np.sum(bs >= 0) + 1)) / (B + 1)), "n": len(y)})
    t = pd.DataFrame(rows)
    t.to_csv(f"{root}/h3_breakdown.csv", index=False, float_format="%.4g")
    return t


def lexicality_did(root, rng):
    """사후 분석. H2(nonword1 < neighbor)는 '비단어는 원래 KL이 낮다'는 일반 효과로도 생길 수 있다.

    표면 중첩 이득을 비단어/실제 단어에서 각각 구해 비교한다.
      benefit_nonword = KL(unrel_typo) - KL(nonword1)      # 오타가 원래 단어와 겹쳐서 얻는 이득
      benefit_real    = KL(unrelated)  - KL(neighbor)      # 다른 실제 단어가 겹쳐서 얻는 이득
    did > 0 이어야 '오타에만 있는 복원'을 주장할 수 있다.
    """
    rows = []
    for m in LMS:
        p = f"{root}/{m}/behavior.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        for met in ("kl", "kl_first", "kl_rest"):
            K = d.pivot(index="id", columns="cond", values=met)
            bn, br = (K.unrel_typo - K.nonword1).to_numpy(), (K.unrelated - K.neighbor).to_numpy()
            r = paired(bn, br, rng)
            rows.append({"model": m, "metric": met, "benefit_nonword": bn.mean(), "benefit_real": br.mean(),
                         "did": r["diff"], "lo": r["lo"], "hi": r["hi"], "p": r["p"], "n": r["n"]})
            # 차이(가산) 척도는 KL의 전체 크기에 좌우되므로 비율 척도로도 본다: 각 그룹의 1 - KL(겹침)/KL(무관)
            X = K[["nonword1", "unrel_typo", "neighbor", "unrelated"]].to_numpy()
            f = lambda s: (1 - s[..., 0] / s[..., 1], 1 - s[..., 2] / s[..., 3])
            (rn, rr), (bn_, br_) = f(X.sum(0)), f(boot(X, rng))
            dd = bn_ - br_
            rows.append({"model": m, "metric": met + "_ratio", "benefit_nonword": rn, "benefit_real": rr, "did": rn - rr,
                         "lo": np.percentile(dd, 2.5), "hi": np.percentile(dd, 97.5),
                         "p": min(1, 2 * min((np.sum(dd <= 0) + 1), (np.sum(dd >= 0) + 1)) / (B + 1)), "n": len(X)})
    t = pd.DataFrame(rows)
    t.to_csv(f"{root}/lexicality_did.csv", index=False, float_format="%.4g")
    return t


def h4_sensitivity(root, rng):
    """resplit은 max(nonword1, clean+1)개 토큰이라 nonword1보다 많을 수 있다 → 토큰 수가 같은 쌍만 재검."""
    rows = []
    for m in LMS:
        p = f"{root}/{m}/behavior.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        K, T = d.pivot(index="id", columns="cond", values="kl"), d.pivot(index="id", columns="cond", values="n_span")
        same = T.resplit == T.nonword1
        for g, idx in {"all": K.resplit.notna(), "same token count": same, "resplit has more": T.resplit > T.nonword1}.items():
            x = K.loc[idx, ["resplit", "nonword1", "unrel_typo"]].dropna()
            if len(x) >= 10:
                rows.append({"model": m, "subset": g, "kl_resplit": x.resplit.mean(), "kl_nonword1": x.nonword1.mean(),
                             **paired(x.resplit.to_numpy(), x.nonword1.to_numpy(), rng)})
    t = pd.DataFrame(rows)
    t.to_csv(f"{root}/h4_sensitivity.csv", index=False, float_format="%.4g")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--stimuli", default="data/stimuli.jsonl")
    a = ap.parse_args()
    plots = f"{a.root}/plots"
    os.makedirs(plots, exist_ok=True)
    rng = np.random.default_rng(1)
    fig_recovery(a.root, plots)
    t, _ = layer_table(a.root, rng)
    if len(t):
        fig_layers(t, "hit", "Identified as the original word", f"{plots}/fig2_identification.png",
                   ["phono", "phono_ctrl", "nonword1", "neighbor"])
        fig_layers(t, "gap_raw", "Raw cosine gap to clean", f"{plots}/fig3_raw_gap.png",
                   ["nonword1", "neighbor", "unrelated"])
    patching(a.root, plots, rng)
    gap_vs_kl(a.root)
    print(h3_breakdown(a.root, a.stimuli, rng).round(4).to_string(index=False))
    print(lexicality_did(a.root, rng).round(4).to_string(index=False))
    print(h4_sensitivity(a.root, rng).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
