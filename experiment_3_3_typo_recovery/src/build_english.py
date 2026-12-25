"""후속 3 자극: 후속 2(build_lexicality)의 영어판.
→ data/semantics_en.npz (영어 위키백과 PPMI-SVD), data/stimuli_english.jsonl

한국어판과 같은 규칙을 쓴다. 자모 슬롯 대신 '글자 위치 + 모음/자음'을 슬롯으로 본다.
  nonword1    글자 1개를 바꾼 비단어 (모음은 모음끼리, 자음은 자음끼리)       house → houke
  neighbor    같은 자리를 바꾼 실제 다른 명사. 의미 유사도 max_sim 이하        house → horse
  unrelated   글자가 거의 겹치지 않고, 의미 유사도·빈도가 neighbor와 같은 명사
  unrel_typo  unrelated의 같은 자리를 바꾼 비단어
"""
import argparse
import json
import math
import os
import random
import re
import warnings
from collections import Counter, defaultdict

import numpy as np

from .build_semantics import Semantics, fit, texts

EN_SHARD = "20231101.en/train-00000-of-00041.parquet"
ABC = "abcdefghijklmnopqrstuvwxyz"


def cls(w, i):
    return "V" if w[i] in "aeiou" or (w[i] == "y" and i > 0) else "C"


def nlp():
    import spacy
    from huggingface_hub import snapshot_download
    warnings.filterwarnings("ignore", message=".*W095.*")
    m = spacy.load(snapshot_download("spacy/en_core_web_sm", ignore_patterns=["*.whl"]),
                   exclude=["parser", "ner", "lemmatizer"])
    m.enable_pipe("senter")
    return m


def build_semantics(a):
    from spacy.lang.en.stop_words import STOP_WORDS
    vocab, ids, docs = {}, [], []
    for k, t in enumerate(texts(a.n_chars, a.seed, EN_SHARD)):
        for w in re.findall(r"[a-z]+", t.lower()):
            if len(w) > 1 and w not in STOP_WORDS:
                ids.append(vocab.setdefault(w, len(vocab)))
                docs.append(k)
    fit(np.asarray(ids, np.int32), np.asarray(docs, np.int32), np.array(list(vocab)), a)


def contexts(wiki_chars):
    """SQuAD 지문 전부 + 위키백과 일부 (SQuAD만으로는 한 글자 이웃이 있는 명사가 367개뿐이다)"""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    squad = sorted({t for f in ("train", "validation") for t in pq.read_table(
        hf_hub_download("rajpurkar/squad", f"plain_text/{f}-00000-of-00001.parquet", repo_type="dataset"),
        columns=["context"])["context"].to_pylist()})
    return squad + [p for t in texts(wiki_chars, 1, EN_SHARD) for p in t.split("\n") if len(p) > 200]


def scan(ctx):
    """소문자 형태의 품사 분포와 후보 문장 {명사: [(문장, 시작, 끝)]}"""
    tags, cand = defaultdict(Counter), defaultdict(list)
    for doc in nlp().pipe(ctx, batch_size=64, n_process=os.cpu_count()):
        for s in doc.sents:
            text, toks = s.text, list(s)
            words = [t for t in toks if t.is_alpha]
            for k, t in enumerate(toks):
                w = t.text
                if not w.isascii() or not w.isalpha():
                    continue
                tags[w.lower()][t.tag_ if w.islower() else "cap"] += 1
                if t.tag_ != "NN" or not w.islower() or not 4 <= len(w) <= 8 or not 60 <= len(text) <= 250 or "\n" in text:
                    continue
                before = sum(x.i < t.i for x in words)
                a = t.idx - s.start_char
                # 관사 a/an은 바꾼 단어의 첫 글자와 어긋날 수 있으므로 뺀다. 단어 양옆은 공백이어야 한다
                if before < 3 or len(words) - before - 1 < 5 or toks[k - 1].lower_ in ("a", "an") \
                        or text[a - 1:a] != " " or text[a + len(w):a + len(w) + 1] != " ":
                    continue
                if len(re.findall(rf"\b{w}\b", text, re.I)) == 1:
                    cand[w].append((text, a, a + len(w)))
    return tags, cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_chars", type=float, default=1e8)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min_count", type=int, default=30)
    ap.add_argument("--dim", type=int, default=300)
    ap.add_argument("--wiki_chars", type=float, default=3e7)
    ap.add_argument("--n_words", type=int, default=600)
    ap.add_argument("--min_freq", type=int, default=8)
    ap.add_argument("--min_tri", type=int, default=5)
    ap.add_argument("--max_sim", type=float, default=.10)
    ap.add_argument("--sim_tol", type=float, default=.03)
    ap.add_argument("--freq_tol", type=float, default=.7)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/semantics_en.npz")
    ap.add_argument("--items", default="data/stimuli_english.jsonl")
    a = ap.parse_args()
    from wordfreq import zipf_frequency
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(a.out):
        build_semantics(a)
    sem = Semantics(a.out)
    tags, cand = scan(contexts(a.wiki_chars))
    # 실제 단어: 문장에서 주로 단수 보통명사로 쓰이는 형태
    lex = {w: c["NN"] for w, c in tags.items() if 4 <= len(w) <= 8 and c["NN"] >= a.min_freq
           and c["NN"] >= .5 * sum(c.values()) and w in sem.ix}
    tri, letters = Counter(), Counter()
    for w, c in tags.items():
        if sum(c.values()) - c["cap"] >= 3:
            for i in range(len(w)):
                tri[f"^{w}$"[i:i + 3]] += 1
                letters[w[i]] += 1
    words = sorted(lex)
    V, lf = sem.vecs[[sem.ix[w] for w in words]], np.array([math.log(lex[w]) for w in words])
    by_len = {n: np.array([len(w) == n for w in words]) for n in range(4, 9)}
    slot_cls = {i: np.array([len(w) > i and cls(w, i) == "V" for w in words]) for i in range(8)}
    rng = random.Random(a.seed)

    def nonword(base, i, avoid=""):
        """i번째 글자를 같은 부류의 글자로 바꾼, 철자는 그럴듯하지만 없는 단어"""
        pool = []
        for ch in ABC:
            w = base[:i] + ch + base[i + 1:]
            if ch != base[i] and ch not in avoid and cls(w, i) == cls(base, i) and w not in tags and w not in sem.ix \
                    and zipf_frequency(w, "en", "large") == 0 and all(tri[f"^{w}$"[k:k + 3]] >= a.min_tri for k in range(len(w))):
                pool.append(w)
        return rng.choices(pool, [letters[w[i]] for w in pool])[0] if pool else None

    def build(w):
        nb = [(x, i) for i in range(len(w)) for ch in ABC for x in [w[:i] + ch + w[i + 1:]]
              if x != w and x in lex and cls(x, i) == cls(w, i)]
        if not nb:
            return "no neighbour", None
        s = V @ sem.vecs[sem.ix[w]]
        nb = [(x, i) for x, i in nb if sem.sim(w, x) <= a.max_sim]
        if not nb:
            return "no unrelated neighbour", None
        rng.shuffle(nb)
        r = "no nonword"
        for n, i in nb:
            nw = nonword(w, i, n[i])
            if not nw:
                continue
            r = "no matched control"
            k = words.index(n)
            ok = by_len[len(w)] & (np.abs(s - s[k]) <= a.sim_tol) & (np.abs(lf - lf[k]) <= a.freq_tol) \
                & (slot_cls[i] == (cls(w, i) == "V"))
            pool = [j for j in np.flatnonzero(ok) if sum(x == y for x, y in zip(words[j], w)) <= 1 and
                    not {words[j][q:q + 3] for q in range(len(w) - 2)} & {w[q:q + 3] for q in range(len(w) - 2)}]
            rng.shuffle(pool)
            for j in pool[:20]:
                u = words[j]
                ut = nonword(u, i)
                if ut and sum(x == y for x, y in zip(ut, w)) <= 1:
                    return "ok", {"word": w, "slot1": [i, cls(w, i)], "freq": lex[w], "freq_neighbor": lex[n],
                                  "freq_unrelated": lex[u], "sim_neighbor": round(float(s[k]), 4),
                                  "sim_unrelated": round(float(s[j]), 4),
                                  "forms": {"clean": w, "nonword1": nw, "neighbor": n, "unrelated": u, "unrel_typo": ut,
                                            "neighbor_split": n, "unrelated_split": u}}
        return r, None

    items, why, pick = [], Counter(), sorted(w for w in lex if cand.get(w))
    rng.shuffle(pick)
    for w in pick:
        r, it = build(w)
        why[r] += 1
        if it:
            text, st, en = rng.choice(sorted(set(cand[w])))
            it.update(id=f"E{len(items):04d}", prefix=text[:st], josa="", suffix=text[en:])
            items.append(it)
            if len(items) >= a.n_words:
                break
    with open(a.items, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"lexicon={len(lex)} candidates={len(pick)} {dict(why)} items={len(items)}")
    print("slots", Counter(i["slot1"][1] for i in items), "position", sorted(Counter(i["slot1"][0] for i in items).items()),
          "length", sorted(Counter(len(i["word"]) for i in items).items()))
    for k in ("sim_neighbor", "sim_unrelated", "freq", "freq_neighbor", "freq_unrelated"):
        print(k, np.round(np.percentile([i[k] for i in items], [25, 50, 75]), 3).tolist())
    for i in items[:40]:
        print("/".join(list(i["forms"].values())[:5]), end="  ")
    print()


if __name__ == "__main__":
    main()
