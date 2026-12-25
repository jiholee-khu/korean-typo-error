"""후속 2 자극: 이웃 단어의 '뜻'을 통제한 새 단어들.  → data/stimuli_lexicality.jsonl

Exp 3.3의 neighbor에는 창업자/창업주처럼 뜻까지 가까운 쌍이 섞여 있었다. 여기서는
  - 3.3에 쓴 단어는 제외하고,
  - unrelated를 neighbor와 의미 유사도(대상 단어 기준)·빈도가 같도록 고른다
    → KL(neighbor)와 KL(unrelated)의 차이는 글자가 겹치는 효과만 남는다.
  - 의미 유사도가 max_sim을 넘는 neighbor는 쓰지 않는다.
  - nonword1, unrel_typo는 neighbor와 같은 음절·같은 자모 슬롯을 바꾼다.
"""
import argparse
import json
import math
import os
import random
from collections import Counter

import numpy as np

from .build_semantics import Semantics
from .build_stimuli import Builder, Sents, load_texts, scan
from .hangul import coda_class, slot_diff
from .model_utils import load_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", default="data/stimuli.jsonl")
    ap.add_argument("--n_contexts", type=int, default=20000)
    ap.add_argument("--n_words", type=int, default=600)
    ap.add_argument("--min_freq", type=int, default=8)
    ap.add_argument("--min_syl", type=int, default=20)
    ap.add_argument("--max_sim", type=float, default=.10)
    ap.add_argument("--sim_tol", type=float, default=.03)
    ap.add_argument("--freq_tol", type=float, default=.7)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/stimuli_lexicality.jsonl")
    a = ap.parse_args()
    from kiwipiepy import Kiwi
    kiwi, sem = Kiwi(num_workers=os.cpu_count()), Semantics()
    nouns, forms, syl, cand = scan(load_texts(a.n_contexts, 42), Sents(kiwi))
    rng = random.Random(a.seed)
    b = Builder(nouns, forms, syl, kiwi, a.min_freq, a.min_syl, rng)
    used = {i["word"] for i in load_items(a.exclude)}
    lex = [w for w in b.lex if w in sem.ix]
    V = sem.vecs[[sem.ix[w] for w in lex]]
    lf = np.array([math.log(b.lex[w]) for w in lex])
    info = [(len(w), coda_class(w)) for w in lex]
    words = sorted(w for w in lex if cand.get(w) and w not in used)
    rng.shuffle(words)
    items, why = [], Counter()

    def nonword(base, slot, avoid):
        w = b.substitute(base, [slot], base, avoid)
        return w if w and w not in sem.ix else None

    def build(w):
        s = V @ sem.vecs[sem.ix[w]]
        ix = {x: k for k, x in enumerate(lex)}
        nb = [(x, sl) for x, sl in b.neighbors(w) if x in ix and s[ix[x]] <= a.max_sim]
        if not nb:
            return "no unrelated neighbour", None
        rng.shuffle(nb)
        for n, slot in nb:
            nw = nonword(w, slot, [n])
            if not nw:
                continue
            k = ix[n]
            pool = [j for j in np.flatnonzero((np.abs(s - s[k]) <= a.sim_tol) & (np.abs(lf - lf[k]) <= a.freq_tol))
                    if info[j] == info[ix[w]] and not set(lex[j]) & set(w) and len(slot_diff(lex[j], w)) >= 3]
            rng.shuffle(pool)
            for j in pool[:20]:
                ut = nonword(lex[j], slot, [])
                if ut and len(slot_diff(ut, w)) >= 3:
                    u = lex[j]
                    return "ok", {"word": w, "slot1": list(slot), "freq": b.lex[w], "freq_neighbor": b.lex[n],
                                  "freq_unrelated": b.lex[u], "sim_neighbor": round(float(s[k]), 4),
                                  "sim_unrelated": round(float(s[j]), 4),
                                  "forms": {"clean": w, "nonword1": nw, "neighbor": n, "unrelated": u, "unrel_typo": ut}}
        return "no matched control", None

    for w in words:
        r, it = build(w)
        why[r] += 1
        if it:
            text, st, en = rng.choice(sorted(set(cand[w])))
            it.update(id=f"L{len(items):04d}", prefix=text[:st], josa=text[st + len(w):en], suffix=text[en:])
            items.append(it)
            if len(items) >= a.n_words:
                break
    with open(a.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    q = lambda k: np.round(np.percentile([i[k] for i in items], [25, 50, 75]), 3).tolist()
    print(f"candidates={len(words)} {dict(why)} items={len(items)}")
    print("slots", Counter(i["slot1"][1] for i in items), "syllables", Counter(len(i["word"]) for i in items))
    for k in ("sim_neighbor", "sim_unrelated", "freq", "freq_neighbor", "freq_unrelated"):
        print(k, q(k))
    for i in items[:25]:
        print("/".join(i["forms"].values()), end="  ")


if __name__ == "__main__":
    main()
