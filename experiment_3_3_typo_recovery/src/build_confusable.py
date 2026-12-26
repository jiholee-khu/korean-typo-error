"""후속 5 자극: 사람이 헷갈리는 글자로 바뀐 '실제 단어'와 '비단어'.  → data/stimuli_confusable.jsonl

단어 두 개를 한 쌍으로 묶고 똑같은 글자 변화를 준다. 한쪽은 실제 단어가 되고 다른 쪽은 비단어가 된다.
             clean   similar(x→y)   random(x→z)   unrelated
  word 쪽     w1     실제 단어       실제 단어      무관한 실제 단어
  typo 쪽     w2     비단어          비단어         무관한 단어에 x→y를 준 비단어
  - x→y: 사람이 실제로 헷갈리는 글자. sound = 소리가 비슷함(ㅐ/ㅔ, ㅈ/ㅊ …), key = 자판에서 옆 글자이면서 후속 4의 실제 오타에 나온 것
  - x→z: sound도 key도 아닌 글자. 두 쪽이 같은 음절 위치·같은 자리(초성/중성/종성)·같은 x, y, z를 쓴다
  - 실제 단어는 원래 단어와 의미 유사도 .10 이하. unrelated는 후속 2처럼 similar와 의미 유사도·빈도를 맞춘다
  - 토큰 수가 가까운 짝을 먼저 고른다 (두 모델 계열의 토크나이저 모두에서)
  - 비단어는 위키백과에서 원래 단어보다 200배 이상 드문 형태
"""
import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .build_real import RATIO, edit, keys
from .build_semantics import Semantics, texts
from .build_stimuli import Builder, Sents, load_texts, scan
from .hangul import adjacent_keys, coda_class, compose, decompose, slot_diff
from .model_utils import load_items

TOKENIZERS = ("Qwen/Qwen3-1.7B-Base", "kakaocorp/kanana-1.5-2.1b-base")
SHARD = "20231101.ko/train-00000-of-00003.parquet"
SOUND = [set("ㅐㅔㅒㅖ"), set("ㅙㅚㅞ"), set("ㅢㅣ"), set("ㅢㅔ"), set("ㄱㄲㅋ"), set("ㄷㄸㅌ"), set("ㅂㅃㅍ"), set("ㅅㅆ"), set("ㅈㅉㅊ")]


def kind(x, y):
    """자모 x를 y로 바꾼 것의 종류. 받침이 생기거나 없어지는 것은 다루지 않는다"""
    if not x or not y:
        return None
    if any({x, y} <= s for s in SOUND):
        return "sound"
    return "key" if y in adjacent_keys(x) else "other"


def put(w, slot, j):
    d = decompose(w)
    d[slot[0]][slot[1]] = j
    return compose(d)


def confusions(path="outputs/real_typo_profile_ko.csv"):
    """후속 4의 실제 오타에서 글자 x를 y로 잘못 쓴 횟수 (방향을 합친다)"""
    c = Counter()
    for r in pd.read_csv(path).itertuples():
        if r.kind == "substitution":
            a, b = keys(r.typo)[0], keys(r.word)[0]
            i = edit(a, b)[1]
            c[frozenset((a[i], b[i]))] += 1
    return c


def _prefix(job):
    import pyarrow.parquet as pq
    path, g, want = job
    c, L = Counter(), {len(w) for w in want}
    for t in pq.ParquetFile(path).read_row_group(g, columns=["text"]).column(0).to_pylist():
        for w in t.split():
            w = w.lstrip("\"'“‘([<《〈「『")
            for n in L:
                if w[:n] in want:
                    c[w[:n]] += 1
    return c


def prefix_count(want):
    """그 형태로 시작하는 어절 수. 조사가 붙은 것과 고유명사까지 잡는다"""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    p, c = hf_hub_download("wikimedia/wikipedia", SHARD, repo_type="dataset"), Counter()
    with Pool(4) as pool:
        for x in pool.imap_unordered(_prefix, [(p, g, want) for g in range(pq.ParquetFile(p).metadata.num_row_groups)], 8):
            c.update(x)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="+", default=["data/stimuli.jsonl", "data/stimuli_lexicality.jsonl"])
    ap.add_argument("--n_pairs", type=int, default=300, help="종류(sound, key)마다")
    ap.add_argument("--n_chars", type=float, default=2.5e7, help="KLUE에 더해 쓸 위키백과 문장의 양")
    ap.add_argument("--min_freq", type=int, default=5)
    ap.add_argument("--max_sim", type=float, default=.10)
    ap.add_argument("--sim_tol", type=float, default=.03)
    ap.add_argument("--freq_tol", type=float, default=.7)
    ap.add_argument("--mate_tol", type=float, default=1.2, help="쌍을 이루는 두 단어의 빈도 차이 (로그)")
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--out", default="data/stimuli_confusable.jsonl")
    a = ap.parse_args()
    from kiwipiepy import Kiwi
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    kiwi, sem, rng = Kiwi(num_workers=os.cpu_count()), Semantics(), random.Random(a.seed)
    nouns, forms, syl, cand = scan(load_texts(20000, 42) + list(texts(a.n_chars, a.seed)), Sents(kiwi))
    b = Builder(nouns, forms, syl, kiwi, a.min_freq, 20, rng)
    used = {i["word"] for p in a.exclude for i in load_items(p)}
    lex = [w for w in b.lex if w in sem.ix]
    ix = {w: k for k, w in enumerate(lex)}
    V, lf = sem.vecs[[sem.ix[w] for w in lex]], np.log([b.lex[w] for w in lex])
    info, conf = [(len(w), coda_class(w)) for w in lex], confusions()
    free = sorted(w for w in lex if cand.get(w) and w not in used)
    print(f"lexicon {len(lex)}, words with a usable sentence and not used before {len(free)}", flush=True)

    # 1. word 쪽: 같은 자리에 헷갈리는 글자(y)와 무관한 글자(z)로 바뀐 실제 단어가 모두 있고 뜻이 먼 단어
    A = defaultdict(list)
    for w in free:
        s, by = V @ sem.vecs[sem.ix[w]], defaultdict(list)
        for n, sl in b.neighbors(w):
            if n in ix and s[ix[n]] <= a.max_sim:
                x, y = decompose(w)[sl[0]][sl[1]], decompose(n)[sl[0]][sl[1]]
                by[sl, x].append((kind(x, y), y, n))
        for (sl, x), ns in by.items():
            zs = [(z, n) for k, z, n in ns if k == "other"]
            for k, y, n in ns:
                if zs and (k == "sound" or k == "key" and conf[frozenset((x, y))] >= 2):
                    A[k].append((w, sl, x, y, n, zs))
    for k, v in A.items():
        print(k, "word-side candidates", len(v), "words", len({c[0] for c in v}))

    # 2. typo 쪽 후보: 같은 자리에 x가 있는 단어. 후보 비단어의 빈도를 한 번에 센다
    has = defaultdict(list)
    for w in lex:
        for i, d in enumerate(decompose(w)):
            for t in range(3):
                has[len(w), coda_class(w), (i, t), d[t]].append(w)
    ed = {(len(c[0]), coda_class(c[0]), c[1], c[2], j) for v in A.values() for c in v for j in [c[3]] + [z for z, _ in c[5]]}
    want = {put(w, sl, j) for n, cc, sl, x, j in ed for w in has[n, cc, sl, x]}
    cnt = prefix_count(frozenset(want | set(lex)))
    memo, toks, nt = {}, [Tokenizer.from_file(hf_hub_download(n, "tokenizer.json")) for n in TOKENIZERS], {}

    def gap(p, q):
        """두 형태의 토큰 수 차이 (두 토크나이저의 합)"""
        for x in (p, q):
            if x not in nt:
                nt[x] = [len(t.encode(" " + x, add_special_tokens=False).ids) for t in toks]
        return sum(abs(i - j) for i, j in zip(nt[p], nt[q]))

    def closest(pool, form, ref):
        g = [gap(form(x), ref) for x in pool]
        return rng.choice([x for x, v in zip(pool, g) if v == min(g)])

    def fake(x, base):
        """비단어인가: 사전·말뭉치에 없고, 음절은 실제로 쓰이며, 받침 부류가 같다"""
        if x not in memo:
            memo[x] = x not in sem.ix and coda_class(x) and b.attested(x) and nouns[x] < 2 and b.is_nonword_shape(x)
        return memo[x] and coda_class(x) == coda_class(base) and cnt[x] * RATIO <= cnt[base]

    def far(u, w):
        return not set(u) & set(w) and len(slot_diff(u, w)) >= 3

    def unrelated(w, n):
        s = V @ sem.vecs[sem.ix[w]]
        k = ix[n]
        pool = [lex[j] for j in np.flatnonzero((np.abs(s - s[k]) <= a.sim_tol) & (np.abs(lf - lf[k]) <= a.freq_tol)) if info[j] == info[ix[w]] and far(lex[j], w)]
        return (closest(pool, lambda q: q, n) if pool else None), s

    items, taken, why = [], set(), Counter()

    def add(pair, side, k, w, sl, xyz, f, extra):
        text, st, en = rng.choice(sorted(set(cand[w])))
        items.append({"id": f"{pair}{side[0]}", "pair": pair, "cluster": extra.pop("cluster"), "side": side, "kind": k, "word": w, "slot1": list(sl), "x": xyz[0], "y": xyz[1],
                      "z": xyz[2], "freq": b.lex[w], **extra, "forms": dict(zip(("clean", "similar", "random", "unrelated"), f)),
                      "prefix": text[:st], "josa": text[st + len(w):en], "suffix": text[en:]})

    for k in ("sound", "key"):
        # 실제 오타에서 많이 나온 글자쌍을 먼저 쓰되 한 글자쌍이 몰리지 않게 섞는다
        byp = defaultdict(list)
        for c in A[k]:
            byp[frozenset(c[2:4])].append(c)
        for v in byp.values():
            rng.shuffle(v)
        order = sorted(((r + 1) / (conf[q] + .5), rng.random(), c) for q, v in byp.items() for r, c in enumerate(v))
        n0 = 0
        for _, _, (w, sl, x, y, n, zs) in order:
            if n0 == a.n_pairs:
                break
            if w in taken:
                continue
            u, s = unrelated(w, n)
            if not u:
                why[k, "no matched unrelated word"] += 1
                continue
            mates = [m for m in has[len(w), coda_class(w), sl, x] if m != w and m not in taken and m not in used and cand.get(m)
                     and abs(lf[ix[m]] - lf[ix[w]]) <= a.mate_tol and fake(put(m, sl, y), m)]
            rng.shuffle(mates)
            # 토큰 수가 가까운 짝, 음절까지 같은 짝, 빈도가 가까운 짝 순으로 먼저
            mates.sort(key=lambda m: (gap(put(m, sl, y), n) + gap(m, w), m[sl[0]] != w[sl[0]], abs(lf[ix[m]] - lf[ix[w]]) > a.freq_tol))
            zs = rng.sample(zs, len(zs))
            hit = next(((m, z, r) for m in mates for z, r in zs if fake(put(m, sl, z), m)), None)
            if not hit:
                why[k, "no partner"] += 1
                continue
            m, z, r = hit
            us = [q for q in has[len(w), coda_class(w), sl, x] if far(put(q, sl, y), m) and abs(lf[ix[q]] - lf[ix[u]]) <= a.freq_tol and fake(put(q, sl, y), q)]
            if not us:
                why[k, "no unrelated non-word"] += 1
                continue
            q = closest(us, lambda v: put(v, sl, y), put(m, sl, y))
            why[k, "ok"] += 1
            pid = f"C{len(items) // 2:04d}"
            cl = "/".join(sorted((w, n)))                                      # 제목→재목과 재목→제목은 한 묶음으로 재표집한다
            add(pid, "word", k, w, sl, (x, y, z), (w, n, r, u), {"cluster": cl, "sim_similar": round(float(s[ix[n]]), 4), "sim_random": round(float(s[ix[r]]), 4),
                "sim_unrelated": round(float(s[ix[u]]), 4), "freq_similar": b.lex[n], "freq_random": b.lex[r], "freq_unrelated": b.lex[u]})
            add(pid, "typo", k, m, sl, (x, y, z), (m, put(m, sl, y), put(m, sl, z), put(q, sl, y)), {"cluster": cl, "same_syllable": m[sl[0]] == w[sl[0]],
                "n_typo_seen": cnt[put(m, sl, y)]})
            taken |= {w, m}
            n0 += 1
    with open(a.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(dict(why))
    d = pd.DataFrame(items)
    print(d.groupby(["kind", "side"])[["freq", "freq_similar", "freq_random", "freq_unrelated", "sim_similar", "sim_random", "sim_unrelated", "same_syllable"]]
          .agg(lambda v: v.dropna().astype(float).median() if v.notna().any() else math.nan).round(3).to_string())
    for k, g in d[d.side == "word"].groupby("kind"):
        print(k, len(g), "clusters", g.cluster.nunique(), "slots", Counter(map(tuple, g.slot1)).most_common(6), Counter("/".join(sorted(p)) for p in zip(g.x, g.y)).most_common(14))
    for k in ("sound", "key"):
        print(k, "  ".join("/".join(i["forms"].values()) + ("  |" if i["side"] == "typo" else " ~") for i in items if i["kind"] == k)[:1500])


if __name__ == "__main__":
    main()
