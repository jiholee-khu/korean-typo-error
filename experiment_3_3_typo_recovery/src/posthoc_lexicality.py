"""후속 2의 사후 점검 (결과를 본 뒤 추가).  python -m src.posthoc_lexicality → outputs/lexicality_posthoc.csv"""
import numpy as np
import pandas as pd

from .analyze import B, LMS
from .analyze_lexicality import C, MODELS, ratios, summary
from .build_semantics import Semantics
from .model_utils import load_items

ROOT = "outputs/lexicality"


def main():
    it = pd.DataFrame(load_items("data/stimuli_lexicality.jsonl")).set_index("id")
    ms = list(MODELS)
    D = {m: pd.read_csv(f"{ROOT}/{m}/behavior.csv") for m in ms}
    K = {m: D[m].pivot(index="id", columns="cond", values="kl")[C] for m in ms}
    ids, rng, rows, dl = K[ms[0]].index, np.random.default_rng(6), [], {}
    W = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=B)

    def delta(X, w):
        f = lambda s: np.subtract(*ratios(s))
        return f(X.sum(0)), f(w @ X)

    for m in ms:
        X = K[m].to_numpy()
        dl[m] = delta(X, W)
        T = D[m].pivot(index="id", columns="cond", values="n_span").loc[ids]
        # 이상치: 네 조건 KL 합이 상위 5%인 단어 제외. 합이 커지는 것은 조건을 가리지 않으므로 방향 편향이 없다
        keep = {"drop top 5% total KL": X.sum(1) <= np.quantile(X.sum(1), .95),
                "same token count (typo = neighbour)": (T.nonword1 == T.neighbor).to_numpy(),
                "first half of words": np.arange(len(ids)) < len(ids) // 2,
                "second half of words": np.arange(len(ids)) >= len(ids) // 2}
        for k, s in keep.items():
            w = rng.multinomial(s.sum(), np.full(s.sum(), 1 / s.sum()), size=B)
            rows.append({"check": f"delta: {k}", "model": m, "n": int(s.sum()), **summary(*delta(X[s], w))})
        J = pd.read_csv(f"{ROOT}/{m}/pair_js.csv")
        J = pd.concat([J, J.rename(columns={"a": "b", "b": "a"})]).set_index(["a", "b", "id"]).js
        g = lambda x, y: J[x, y].reindex(ids).to_numpy()
        ch = (g("nonword1", "neighbor") - g("nonword1", "clean")) - (g("unrel_typo", "neighbor") - g("unrel_typo", "clean"))
        f = it.loc[ids]
        for k, s in {"all": np.ones(len(ids), bool), "neighbour at least as frequent": (f.freq_neighbor >= f.freq).to_numpy(),
                     "same token count (clean = neighbour)": (T.clean == T.neighbor).to_numpy()}.items():
            w = rng.multinomial(s.sum(), np.full(s.sum(), 1 / s.sum()), size=B)
            rows.append({"check": f"context choice / JS(typo, neighbour): {k}", "model": m, "n": int(s.sum()),
                         **summary(ch[s].sum() / g("nonword1", "neighbor")[s].sum(), (w @ ch[s]) / (w @ g("nonword1", "neighbor")[s]))})
    for a, b in (("kanana_8b", "qwen3_8b_base"), ("kanana_2_1b", "qwen3_1_7b_base")):
        rows.append({"check": "delta: Kanana - Qwen3", "model": f"{a} - {b}", "n": len(ids),
                     **summary(dl[a][0] - dl[b][0], dl[a][1] - dl[b][1])})
    # 주 실험(173단어)을 이웃의 의미 유사도로 3등분: 후속 2를 설계하게 된 탐색 신호
    sem = Semantics()
    sim = pd.Series({i["id"]: sem.sim(i["word"], i["forms"]["neighbor"]) for i in load_items("data/stimuli.jsonl")}).dropna()
    for m in LMS:
        X = pd.read_csv(f"outputs/{m}/behavior.csv").pivot(index="id", columns="cond", values="kl")[C]
        for k, i in zip(("low", "mid", "high"), np.array_split(sim.sort_values().index, 3)):
            w = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=B)
            rows.append({"check": f"main experiment, delta: {k} neighbour similarity", "model": m, "n": len(i),
                         **summary(*delta(X.loc[i].to_numpy(), w))})
    t = pd.DataFrame(rows)
    t.to_csv("outputs/lexicality_posthoc.csv", index=False, float_format="%.4g")
    print(t.drop(columns=["lo90", "hi90"]).round(3).to_string(index=False))
    g = pd.read_csv("outputs/lexicality_gaps.csv")
    g = g[g.layer >= 1].sort_values("layer").groupby(["model", "cond"]).gap.agg(["max", "last"])
    print((100 * (1 - g["last"] / g["max"])).unstack().round(0))


if __name__ == "__main__":
    main()
