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
C = {"phono": "#257de0", "phono_ctrl": "#f47230", "nonword1": "#00b894", "neighbor": "#f2a600"}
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
                        ha="center", fontsize=7, color=INK)
        ax.set_yticks(y, [LABEL[o] for o in order])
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
    fig.legend(h, l, loc="lower center", ncol=len(conds), frameon=False, bbox_to_anchor=(.5, -.12), fontsize=8)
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
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.12), fontsize=8)
    fig.savefig(f"{plots}/fig4_patching.png")
    plt.close(fig)
    return t


def gap_vs_kl(root):
    """자연 문장: 레이어 l의 raw gap이 같은 단어·조건의 KL을 예측하는가 (조건 내 Spearman)."""
    rows = []
    for m in LMS:
        p = f"{root}/{m}/sentence_gaps.parquet"
        if not os.path.exists(p):
            continue
        d = pd.read_parquet(p).merge(pd.read_csv(f"{root}/{m}/behavior.csv")[["id", "cond", "kl"]], on=["id", "cond"])
        for (l, c), g in d[d.cond.isin(["nonword1", "phono", "phono_ctrl", "neighbor"])].groupby(["layer", "cond"]):
            rows.append({"model": m, "layer": l, "cond": c, "spearman": g.gap.corr(g.kl, method="spearman")})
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
    t = pd.DataFrame(rows)
    t.to_csv(f"{root}/h3_breakdown.csv", index=False, float_format="%.4g")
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
        fig_layers(t, "gap_raw", "Raw cosine gap to clean", f"{plots}/fig3_raw_gap.png", ["nonword1", "neighbor"])
    patching(a.root, plots, rng)
    gap_vs_kl(a.root)
    print(h3_breakdown(a.root, a.stimuli, rng).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
