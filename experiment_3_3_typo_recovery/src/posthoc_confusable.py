"""후속 5의 사후 점검 (결과를 본 뒤 추가).  python -m src.posthoc_confusable → outputs/confusable_posthoc.csv"""
import numpy as np
import pandas as pd

from .analyze_confusable import COND, cluster_weights, stats
from .analyze_lexicality import MODELS, summary
from .analyze_real import NB, weights
from .build_confusable import kind, prefix_count
from .build_real import edit, keys
from .model_utils import load_items

KINDS = ["sound, vowels", "sound, consonants", "key", "other"]
VOWELS = set("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
FAMILY = {"8B: Kanana - Qwen3": ("kanana_8b", "qwen3_8b_base"), "small: Kanana - Qwen3": ("kanana_2_1b", "qwen3_1_7b_base"),
          "Kanana: 8B - small": ("kanana_8b", "kanana_2_1b"), "Qwen3: 8B - small": ("qwen3_8b_base", "qwen3_1_7b_base")}


def label(x, y):
    """글자쌍을 KINDS 중 하나로"""
    k = kind(x, y)
    return ("sound, vowels" if x in VOWELS else "sound, consonants") if k == "sound" else k


def pair_of(clean, typo):
    """글자 바꿈 오타에서 바뀐 두 글자"""
    a, b = keys(clean)[0], keys(typo)[0]
    i = edit(a, b)[1]
    return a[i], b[i]


def ratio(z, w):
    """KL(첫 열) / KL(둘째 열) − 1: (추정값, 부트스트랩)"""
    s = w @ z
    return z[:, 0].sum() / z[:, 1].sum() - 1, s[:, 0] / s[:, 1] - 1


def main():
    it = pd.DataFrame(load_items("data/stimuli_confusable.jsonl")).set_index("id")
    P, Y = (it[it.side == s].set_index("pair") for s in ("word", "typo"))
    lab = pd.Series([label(x, y) for x, y in zip(P.x, P.y)], index=P.index).to_numpy()
    # 두 비단어로 시작하는 어절이 위키백과 표본에 하나도 없는 쌍
    seen = prefix_count(frozenset(f[c] for f in Y.forms for c in COND[:2]))
    unseen = np.array([seen[f["similar"]] == seen[f["random"]] == 0 for f in Y.forms])
    W = cluster_weights(P.cluster, 26)

    real = pd.DataFrame(load_items("data/stimuli_real_ko.jsonl")).set_index("id")
    real = real[real.kind == "substitution"]
    from kiwipiepy import Kiwi
    kw = Kiwi(num_workers=1)
    real["noun"] = [all(t.tag[0] in "NXJ" for t in kw.tokenize(w)) for w in real.word]
    real["lab"] = [label(*pair_of(f["clean"], f["real"])) for f in real.forms]
    mix = {"substitutions": real.lab.value_counts(normalize=True), "noun substitutions": real[real.noun].lab.value_counts(normalize=True)}
    print(pd.concat(mix, axis=1).round(3).to_string(), real.noun.sum(), len(real), "unseen", unseen.sum())
    print("follow-up 5", pd.Series(lab).value_counts(normalize=True).round(3).to_dict())

    path, root, cs, is_first = NB["ko"]
    first = {i["id"]: is_first(i["slot1"]) for i in load_items(path)}
    p = (pd.read_csv("outputs/real_typo_profile_ko.csv").key == 0).mean()
    rows, keep = [], {}
    add = lambda check, m, n, est, bs: rows.append({"check": check, "model": m, "n": int(n), **summary(est, bs)})
    for m in MODELS:
        d = pd.read_csv(f"outputs/confusable/{m}/behavior.csv", keep_default_na=False)
        T, D, NT, ND = (d.pivot(index="id", columns="cond", values=v).loc[[q + s for q in P.index], COND].to_numpy() for v in ("kl", "n_span") for s in "tw")
        o, b = stats(T.sum(0), D.sum(0)), stats(W @ T, W @ D)
        keep[m] = o, b
        # 무관한 단어를 기준으로 쓰지 않는 비교: 비슷한 글자의 효과가 오타에서 더 큰가
        add("similar-letter effect: typo - real word", m, len(P), o["similarity_typo"] - o["similarity_word"], b["similarity_typo"] - b["similarity_word"])
        add("typo forms not attested: similar-letter effect, typos", m, unseen.sum(), *ratio(T[unseen], W[:, unseen]))
        q = NT[:, 0] == NT[:, 1]
        add("same number of tokens, similar and random: similar-letter effect, typos", m, q.sum(), *ratio(T[q], cluster_weights(P.cluster[q], 27)))
        q &= ND[:, 0] == ND[:, 1]
        w = cluster_weights(P.cluster[q], 27)
        x, y = ratio(T[q], w), ratio(D[q], w)
        add("same number of tokens, similar and random: typo - real word", m, q.sum(), x[0] - y[0], x[1] - y[1])
        print(m, "tokens (similar, random, unrelated): typo", NT.mean(0).round(2), "word", ND.mean(0).round(2))
        g = {}
        for i, k in enumerate(KINDS[:3]):
            q = lab == k
            w = cluster_weights(P.cluster[q], 30 + i)
            g[k] = {"t": ratio(T[q], w), "w": ratio(D[q], w)}
        # 후속 4(실제 오타 / 합성 오타 − 1)를 같은 종류 구분으로
        R = pd.read_csv(f"outputs/real/ko/{m}/behavior.csv").pivot(index="id", columns="cond", values="kl")[["real", "synth"]]
        for k in KINDS:
            z = R.loc[real.index[real.lab == k]].to_numpy()
            add(f"real typos, {k}", m, len(z), *ratio(z, weights(len(z), 28)))
        N = pd.read_csv(f"{root}/{m}/behavior.csv").pivot(index="id", columns="cond", values="kl")[cs]
        f = np.array([first[i] for i in N.index])
        u, v = N[f].to_numpy(), N[~f].to_numpy()
        tot = [p * c + (1 - p) * d for c, d in ((u.mean(0), v.mean(0)), (weights(len(u), 17) @ u / len(u), weights(len(v), 18) @ v / len(v)))]
        for name, q in (("substitutions", real.index), ("noun substitutions", real.index[real.noun])):
            z = R.loc[q].to_numpy()
            r = ratio(z, weights(len(z), 19))
            # 규칙으로 만든 오타와 실제 단어의 효과를 실제 오타의 종류 비율로 가중한다 (그 밖의 글자는 효과 0)
            e, s = ([sum(mix[name].get(k, 0) * g[k][side][j] for k in g) for j in (0, 1)] for side in "tw")
            add(f"{name}: real typos / synthetic - 1", m, len(z), *r)
            add(f"{name}: expected from rule-made typos", m, len(z), *e)
            add(f"{name}: real minus expected", m, len(z), *(r[j] - e[j] for j in (0, 1)))
            for lb, c in (("as before", (0, 0)), ("real words also changed to confusable letters", s)):
                add(f"{name}: derived typo-specific benefit, {lb}", m, len(N),
                    *(tot[j][..., 2] / tot[j][..., 3] * (1 + c[j]) - (1 + r[j]) * tot[j][..., 0] / tot[j][..., 1] for j in (0, 1)))
    for c, (a, b) in FAMILY.items():
        for k in ("delta_similar", "similarity_typo", "delta_random"):
            add(f"{k}, {c}", "", len(P), keep[a][0][k] - keep[b][0][k], keep[a][1][k] - keep[b][1][k])
    t = pd.DataFrame(rows)
    t.to_csv("outputs/confusable_posthoc.csv", index=False, float_format="%.4g")
    t["ci"] = [f"{a:+.3f} [{b:+.3f},{c:+.3f}]" for a, b, c in zip(t.est, t.lo, t.hi)]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    d = t[t.model != ""]
    print(d.pivot(index="check", columns="model", values="ci")[list(MODELS)].join(d.groupby("check").n.first()).loc[d.check.unique()].to_string())
    print(t[t.model == ""][["check", "ci", "p"]].to_string(index=False))


if __name__ == "__main__":
    main()
