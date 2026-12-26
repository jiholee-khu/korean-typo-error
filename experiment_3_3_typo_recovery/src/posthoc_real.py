"""후속 4의 사후 점검 (결과를 본 뒤 추가).  python -m src.posthoc_real → outputs/real_posthoc.csv"""
import json

import numpy as np
import pandas as pd

from .analyze_lexicality import MODELS, summary
from .analyze_real import LANG, NB, weights
from .build_real import English, Korean, count, edit, keys
from .hangul import adjacent_keys
from .model_utils import load_items

# 소리가 같거나 비슷해 헷갈리는 자모 (발음 때문에 틀리는 맞춤법 오류)
SOUND = [set("ㅐㅔ"), set("ㅒㅖㅔㅐ"), set("ㅙㅚㅞ"), set("ㅢㅣㅔ"), set("ㄱㄲㅋ"), set("ㄷㄸㅌ"), set("ㅂㅃㅍ"), set("ㅅㅆ"), set("ㅈㅉㅊ")]
ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]


def near(a, b, lang):
    if lang == "ko":
        return b in adjacent_keys(a)
    at = {c: (r, i + .25 * r + .25 * (r == 2)) for r, row in enumerate(ROWS) for i, c in enumerate(row)}
    return abs(at[a][0] - at[b][0]) <= 1 and abs(at[a][1] - at[b][1]) <= 1


def cause(o, w, lang):
    """글자 바꿈 오타를 소리가 비슷한 것 / 옆 키 / 그 밖으로 나눈다"""
    a, b = keys(o)[0], keys(w)[0]
    k, i = edit(a, b)
    if k != "substitution":
        return k
    x, y = a[i], b[i]
    alike = any({x, y} <= s for s in SOUND) if lang == "ko" else {x, y} <= set("aeiouy")
    return "substitution, sounds alike" if alike else "substitution, neighbouring key" if near(y, x, lang) else "substitution, other"


def main():
    from huggingface_hub import hf_hub_download
    rows = []
    for lang in LANG:
        it = pd.DataFrame(load_items(f"data/stimuli_real_{lang}.jsonl")).set_index("id")
        F = pd.DataFrame(it.forms.tolist(), index=it.index)
        shard = hf_hub_download("wikimedia/wikipedia", (Korean if lang == "ko" else English).shard, repo_type="dataset")
        c = count([shard], frozenset(F.real) | frozenset(F.synth))
        full = json.load(open(f"data/wiki_counts_{lang}.json", encoding="utf-8"))          # 고친 뒤 스냅샷에서의 빈도
        unseen = F.apply(lambda r: c[r.real] == c[r.synth] == 0 and full.get(r.real, 0) == 0, axis=1)
        if lang == "en":
            from wordfreq import zipf_frequency
            unseen &= F.apply(lambda r: all(zipf_frequency(x, "en", "large") == 0 for x in (r.real, r.synth)), axis=1)
        G = {"sentence where the typo occurred": it.own_context, "another sentence": ~it.own_context,
             "neither form attested in the corpus": unseen, "real typo attested": F.real.map(lambda x: c[x] + full.get(x, 0) > 0)}
        cz = pd.Series([cause(o, w, lang) for o, w in zip(F.real, F.clean)], index=it.index)
        G |= {k: cz == k for k in sorted(cz.unique())}
        sub = it.kind == "substitution"
        like = sub
        if lang == "ko":
            from kiwipiepy import Kiwi
            kw = Kiwi(num_workers=1)
            noun = pd.Series([all(t.tag[0] in "NXJ" for t in kw.tokenize(w)) for w in it.word], index=it.index)
            G |= {"nouns": noun, "verbs and other words": ~noun}
            like = sub & noun
        G["same kind as the neighbour comparison"] = like
        path, root, cs, is_first = NB[lang]
        first = {i["id"]: is_first(i["slot1"]) for i in load_items(path)}
        p = (pd.read_csv(f"outputs/real_typo_profile_{lang}.csv").key == 0).mean()
        for m in MODELS:
            K = pd.read_csv(f"outputs/real/{lang}/{m}/behavior.csv").pivot(index="id", columns="cond", values="kl")
            keep = {}
            for g, q in G.items():
                Z = K.loc[q.reindex(K.index).to_numpy(bool), ["real", "synth"]].to_numpy()
                W = weights(len(Z), 19)
                r = Z[:, 0].sum() / Z[:, 1].sum() - 1, (W @ Z[:, 0]) / (W @ Z[:, 1]) - 1
                keep[g] = r
                rows.append({"lang": lang, "check": g, "model": m, "n": len(Z), **summary(*r)})
            # 환산 추정을 이웃 비교와 같은 종류(한국어 명사, 글자 바꿈)의 R로 다시 계산
            N = pd.read_csv(f"{root}/{m}/behavior.csv").pivot(index="id", columns="cond", values="kl")[cs]
            f = np.array([first[i] for i in N.index])
            a, b = N[f].to_numpy(), N[~f].to_numpy()
            tot = [p * u + (1 - p) * v for u, v in ((a.mean(0), b.mean(0)), (weights(len(a), 17) @ a / len(a), weights(len(b), 18) @ b / len(b)))]
            for lab, g in (("same kind only", "same kind as the neighbour comparison"), ("unseen forms only", "neither form attested in the corpus")):
                d = [t[..., 2] / t[..., 3] - (1 + r) * t[..., 0] / t[..., 1] for t, r in zip(tot, keep[g])]
                rows.append({"lang": lang, "check": f"derived typo-specific benefit, {lab}", "model": m, "n": len(N), **summary(*d)})
    t = pd.DataFrame(rows)
    t.to_csv("outputs/real_posthoc.csv", index=False, float_format="%.4g")
    t["ci"] = [f"{a:+.2f} [{b:+.2f},{c:+.2f}]" for a, b, c in zip(t.est, t.lo, t.hi)]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    for lang in LANG:
        d = t[t.lang == lang]
        print(lang, "\n", d.pivot(index="check", columns="model", values="ci").join(d.groupby("check").n.first()).to_string(), "\n")


if __name__ == "__main__":
    main()
