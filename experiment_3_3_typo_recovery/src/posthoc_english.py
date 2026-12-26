"""후속 3의 사후 점검 (결과를 본 뒤 추가).  python -m src.posthoc_english → outputs/english_posthoc.csv"""
import numpy as np
import pandas as pd

from .analyze import B, holm
from .analyze_english import CS, EN, KO
from .analyze_lexicality import C, MODELS, ratios, summary
from .model_utils import load_items


def main():
    it = pd.DataFrame(load_items("data/stimuli_english.jsonl")).set_index("id")
    ko = pd.DataFrame(load_items("data/stimuli_lexicality.jsonl")).set_index("id")
    rng, rows = np.random.default_rng(12), []

    def delta(X):
        w = rng.multinomial(len(X), np.full(len(X), 1 / len(X)), size=B)
        f = lambda s: np.subtract(*ratios(s))
        return f(X.sum(0)), f(w @ X)

    def add(check, m, X):
        d = delta(X)
        rows.append({"check": check, "model": m, "n": len(X), **summary(*d)})
        return d

    def diff(check, m, a, b):
        rows.append({"check": check, "model": m, "n": 600, **summary(a[0] - b[0], a[1] - b[1])})

    for m in MODELS:
        d = pd.read_csv(f"{EN}/{m}/behavior.csv")
        K = d.pivot(index="id", columns="cond", values="kl")
        ids = K.index
        T = d.pivot(index="id", columns="cond", values="n_span").loc[ids]
        s = it.loc[ids]
        pos = s.slot1.map(lambda x: x[0])
        total = K[CS].sum(axis=1)
        half = np.arange(len(ids)) < len(ids) // 2
        sub = {"first half of words": half, "second half of words": ~half,
               "drop top 5% total KL": (total <= total.quantile(.95)).to_numpy(),
               "4-letter words": (s.word.str.len() == 4).to_numpy(), "5-8 letter words": (s.word.str.len() > 4).to_numpy(),
               "original and neighbour both one token": ((T.clean == 1) & (T.neighbor == 1)).to_numpy(),
               "neighbour at least as frequent": (s.freq_neighbor >= s.freq).to_numpy()}
        for k, q in sub.items():
            add(f"split words, {k}", m, K.loc[q, CS].to_numpy())
        # 틀린 글자의 위치: 단어의 첫 글자(한국어는 첫 음절의 초성)인가, 그 뒤인가
        E1 = add("split words, typo in the first letter", m, K.loc[(pos == 0).to_numpy(), CS].to_numpy())
        E2 = add("split words, typo in a later letter", m, K.loc[(pos > 0).to_numpy(), CS].to_numpy())
        k = pd.read_csv(f"{KO}/{m}/behavior.csv").pivot(index="id", columns="cond", values="kl")[C]
        first = ko.loc[k.index].slot1.map(lambda x: tuple(x) == (0, 0)).to_numpy()
        K1 = add("Korean, typo in the first jamo", m, k[first].to_numpy())
        K2 = add("Korean, typo in a later jamo", m, k[~first].to_numpy())
        diff("English (split): first - later letter", m, E1, E2)
        diff("Korean: first - later jamo", m, K1, K2)
        diff("English (split) - Korean, first letter/jamo only", m, E1, K1)
        diff("English (split) - Korean, later letters/jamo only", m, E2, K2)
        # 두 언어에서 위치 비중을 반반으로 맞춘 차이
        diff("English (split) - Korean, positions weighted equally", m, [(E1[i] + E2[i]) / 2 for i in (0, 1)], [(K1[i] + K2[i]) / 2 for i in (0, 1)])
        # KL을 재는 위치: 단어 바로 뒤 한 토큰과 그 다음부터. 한국어는 첫 위치가 조사 뒤라 언어 간 차이가 생길 수 있다
        for v, lab in (("kl_first", "first position only"), ("kl_rest", "later positions only")):
            add(f"split words, {lab}", m, d.pivot(index="id", columns="cond", values=v).loc[ids, CS].to_numpy())
            k = pd.read_csv(f"{KO}/{m}/behavior.csv").pivot(index="id", columns="cond", values=v)[C]
            add(f"Korean, {lab}", m, k.to_numpy())
    # 첫 글자 효과가 오타 쪽에서 오는가, 비교 대상인 실제 단어 쪽에서 오는가: 위치별 겹침 이득
    rng = np.random.default_rng(13)
    first = it.slot1.map(lambda x: x[0] == 0)
    for m in MODELS:
        K = pd.read_csv(f"{EN}/{m}/behavior.csv").pivot(index="id", columns="cond", values="kl")[CS]
        for lab, q in (("first", first), ("later", ~first)):
            X = K[q.loc[K.index]].to_numpy()
            o, b = ratios(X.sum(0)), ratios(rng.multinomial(len(X), np.full(len(X), 1 / len(X)), size=B) @ X)
            for i, who in enumerate(("typo", "real word (split)")):
                rows.append({"check": f"overlap benefit of the {who}, {lab} letter", "model": m, "n": len(X), **summary(o[i], b[i])})
    t = pd.DataFrame(rows)
    e = pd.read_csv("outputs/english_tests.csv")
    e = e[e.test == "secondary: delta English (split) - Korean"].drop(columns=["test", "p_holm", "verdict"])
    t = pd.concat([t, e.assign(check="delta English (split) - Korean, Holm over models", p_holm=holm(e.p.to_numpy()))])
    t.to_csv("outputs/english_posthoc.csv", index=False, float_format="%.4g")
    t["ci"] = [f"{a:+.3f} [{b:.3f}, {c:.3f}]" for a, b, c in zip(t.est, t.lo, t.hi)]
    pd.set_option("display.width", 220)
    print(t.pivot(index="check", columns="model", values="ci").to_string())
    print(t[t.p_holm.notna()][["model", "p", "p_holm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
