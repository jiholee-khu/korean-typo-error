"""후속 4 자극: 사람이 실제로 낸 오타 (위키백과에서 편집자가 고친 것).
  python -m src.build_real ko  → data/stimuli_real_ko.jsonl, outputs/real_typo_profile_ko.csv

조건 (한 단어 안에서 비교)
  clean   고친 뒤의 단어                                             대부분의 / currently
  real    사람이 실제로 낸 오타                                      대두분의 / curretly
  synth   같은 자리를 무작위 글자 하나로 바꾼 합성 오타 (지금까지의 자극과 같은 규칙)
  garble  단어 전체를 무작위 글자로 바꾼 비단어 (겹치는 글자 없음)
"""
import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from multiprocessing import Pool

import pandas as pd

from .hangul import SLOTS, compose, decompose, is_syllable

SPLIT = {**dict(zip("ㅘㅙㅚㅝㅞㅟㅢ", ("ㅗㅏ", "ㅗㅐ", "ㅗㅣ", "ㅜㅓ", "ㅜㅔ", "ㅜㅣ", "ㅡㅣ"))),
         **dict(zip("ㄳㄵㄶㄺㄻㄼㄽㄾㄿㅀㅄ", ("ㄱㅅ", "ㄴㅈ", "ㄴㅎ", "ㄹㄱ", "ㄹㅁ", "ㄹㅂ", "ㄹㅅ", "ㄹㅌ", "ㄹㅍ", "ㄹㅎ", "ㅂㅅ")))}
WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")
RATIO, MIN_COUNT, MAX_PAGES = 200, 20, 2


def keys(w):
    """누른 키의 열과, 각 키가 속한 자리. 한글은 (음절, 0 초성/1 중성/2 종성), 로마자는 (글자 위치, 0)"""
    ks, at = [], []
    for i, ch in enumerate(w):
        parts = [(s, j) for s, j in enumerate(decompose(ch)[0]) if j] if is_syllable(ch) else [(0, ch)]
        for s, j in parts:
            for k in SPLIT.get(j, j):
                ks.append(k)
                at.append((i, s))
    return ks, at


def edit(a, b):
    """키 열 a(오타)와 b(맞는 단어)가 키 입력 하나 차이면 (종류, b에서의 위치)"""
    n, m = len(a), len(b)
    i = next((i for i in range(min(n, m)) if a[i] != b[i]), min(n, m))
    if n == m and a[i + 1:] == b[i + 1:]:
        return "substitution", i
    if n == m and a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:]:
        return "transposition", i
    if n == m - 1 and a[i:] == b[i + 1:]:
        return "omission", i
    if n == m + 1 and a[i + 1:] == b[i:]:
        return "insertion", i
    return None


def _count(job):
    import pyarrow.parquet as pq
    path, g, want = job
    c = Counter()
    for t in pq.ParquetFile(path).read_row_group(g, columns=["text"]).column(0).to_pylist():
        c.update(w for w in WORD.findall(t) if w in want)
    return c


def count(paths, want, procs=4):
    """위키백과 파일들에서 want에 든 단어 형태의 빈도"""
    import pyarrow.parquet as pq
    jobs = [(p, g, want) for p in paths for g in range(pq.ParquetFile(p).metadata.num_row_groups)]
    c = Counter()
    with Pool(procs) as pool:
        for x in pool.imap_unordered(_count, jobs, 8):
            c.update(x)
    return c


class Korean:
    shard = "20231101.ko/train-00000-of-00003.parquet"

    def __init__(self):
        from kiwipiepy import Kiwi
        self.kiwi = Kiwi(num_workers=1)
        self.syl, self.slot = Counter(), [Counter(), Counter(), Counter()]

    def learn(self, sample):
        """음절·자모 빈도와, 실제로 쓰이는 형태소 목록"""
        for t in sample:
            self.syl.update(ch for ch in t if is_syllable(ch))
        for ch, f in self.syl.items():
            for s, j in enumerate(decompose(ch)[0]):
                self.slot[s][j] += f
        self.known = Counter(x.form for toks in self.kiwi.tokenize(sample) for x in toks)

    def valid(self, w):
        return all(is_syllable(c) or "ㄱ" <= c <= "ㅣ" for c in w)

    def reject(self, old, new):
        """조사만 고친 것(문법 수정)과 고유명사·사전에 없는 말(외래어 표기 통일)을 뺀다"""
        if not all(map(is_syllable, new)):
            return "not Hangul"
        t = self.kiwi.tokenize(new)
        j = len(t)
        while j and t[j - 1].tag[0] == "J":
            j -= 1
        if j < len(t) and old.startswith(new[:t[j].start]):
            return "particle only"
        if any(x.tag in ("NNP", "SL", "SH") or self.known[x.form] < 3 for x in t[:j]):
            return "proper noun or unknown word"

    def attested(self, w):
        return all(self.syl[ch] >= 20 for ch in w)

    def synth(self, w, at, rng, n=12):
        i, s = at
        out, pool = [], [j for j in SLOTS[s] if j != decompose(w)[i][s] and self.slot[s][j]]
        for _ in range(200):
            d = decompose(w)
            d[i][s] = rng.choices(pool, [self.slot[s][j] for j in pool])[0]
            x = compose(d)
            if self.attested(x) and x not in out:
                out.append(x)
            if len(out) == n:
                break
        return out

    def garble(self, w, rng, n=6):
        out, syl = [], [c for c in self.syl if self.syl[c] >= 20]
        f = [self.syl[c] for c in syl]
        while len(out) < n:
            x = "".join(next(c for c in iter(lambda: rng.choices(syl, f)[0], None)
                             if not any(p and p == q for p, q in zip(decompose(c)[0], decompose(o)[0]))) for o in w)
            if not set(x) & set(w):
                out.append(x)
        return out

    def is_word(self, w):
        return False                                            # 말뭉치 빈도로만 판단한다


class English:
    shard = "20231101.en/train-00000-of-00041.parquet"

    def __init__(self):
        from spylls.hunspell import Dictionary
        self.dic = Dictionary.from_files("en_US")
        self.tri, self.letters = Counter(), Counter()

    def learn(self, sample):
        from wordfreq import top_n_list
        for w in top_n_list("en", 30000):
            if w.isascii() and w.isalpha():
                self.letters.update(w)
                self.tri.update(f"^{w}$"[i:i + 3] for i in range(len(w)))

    def valid(self, w):
        return w.isascii() and w.isalpha() and w.islower() and len(w) >= 4

    def reject(self, old, new):
        if self.is_word(old):
            return "typo is a dictionary word"

    def pool(self, w, i):
        v = "aeiou"
        return [c for c in "abcdefghijklmnopqrstuvwxyz" if c != w[i] and (c in v) == (w[i] in v)]

    def plausible(self, w):
        return all(self.tri[f"^{w}$"[k:k + 3]] >= 5 for k in range(len(w)))

    def synth(self, w, at, rng, n=12):
        i = at[0]
        c = [x for ch in self.pool(w, i) for x in [w[:i] + ch + w[i + 1:]] if self.plausible(x)]
        out = []
        while c and len(out) < n:
            out.append(rng.choices(c, [self.letters[x[i]] for x in c])[0])
            c.remove(out[-1])
        return out

    def garble(self, w, rng, n=6):
        out = []
        for _ in range(4000):
            x = ""
            for i in range(len(w)):
                c = [q for q in self.pool(w, i) if self.tri[f"^{x}{q}"[-3:]] >= 5 or not x]
                if not c:
                    break
                x += rng.choices(c, [self.letters[q] for q in c])[0]
            if len(x) == len(w) and self.plausible(x):
                out.append(x)
            if len(out) == n:
                break
        return out

    def is_word(self, w):
        return self.dic.lookup(w)


def usable(text, st, w):
    """앞뒤로 단어가 셋 이상 있고, 단어 앞이 공백이며, 그 단어가 한 번만 나오는 문장"""
    a, b = text[:st], text[st + len(w):]
    return 30 <= len(text) <= 300 and a.endswith(" ") and len(a.split()) >= 3 and len(b.split()) >= 3 and text.count(w) == 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=["ko", "en"])
    ap.add_argument("--n_words", type=int, default=500)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    rng, L = random.Random(a.seed), Korean() if a.lang == "ko" else English()
    shard = hf_hub_download("wikimedia/wikipedia", L.shard, repo_type="dataset")
    texts = pq.read_table(shard, columns=["text"])["text"]
    L.learn([texts[i].as_py()[:3000] for i in rng.sample(range(len(texts)), 4000)])

    # 1. 오타 고르기: 고치기 전 형태가 고친 형태보다 200배 이상 드물고, 키 입력 하나 차이인 것
    freq = json.load(open(f"data/wiki_counts_{a.lang}.json", encoding="utf-8"))
    pairs, why = defaultdict(list), Counter()
    for e in map(json.loads, open(f"data/wiki_edits_{a.lang}.jsonl", encoding="utf-8")):
        if L.valid(e["old"]) and L.valid(e["new"]):
            k = edit(keys(e["old"])[0], keys(e["new"])[0])
            if k and freq.get(e["new"], 0) >= MIN_COUNT and freq.get(e["old"], 0) * RATIO <= freq[e["new"]]:
                pairs[e["old"], e["new"]].append({**e, "kind": k[0], "pos": k[1]})
    typos = {}
    for (o, w), es in pairs.items():
        r = f"more than {MAX_PAGES} pages" if len({e["page"] for e in es}) > MAX_PAGES else L.reject(o, w)
        why[r or "typo"] += 1
        if not r:
            typos[o, w] = es
    prof = []
    for (o, w), es in typos.items():
        ks, at = keys(w)
        i = min(es[0]["pos"], len(ks) - 1)
        prof.append({"typo": o, "word": w, "kind": es[0]["kind"], "key": es[0]["pos"], "n_keys": len(ks), "unit": at[i][0], "slot": at[i][1]})
    prof = pd.DataFrame(prof)
    os.makedirs("outputs", exist_ok=True)
    prof.to_csv(f"outputs/real_typo_profile_{a.lang}.csv", index=False)

    # 2. 문장: 오타가 실제로 났던 문장. 쓸 수 없으면(너무 짧음 등) 그 단어가 나오는 다른 위키백과 문장
    ctx, need = {}, defaultdict(list)
    for p, es in typos.items():
        s = [(e["text"], e["start"]) for e in es if usable(e["text"], e["start"], p[1])]
        if s:
            ctx[p] = (*rng.choice(s), True)
        else:
            need[p[1]].append(p)
    own = len(ctx)
    if own < 1.4 * a.n_words:                                   # 뒤 단계에서 빠지는 것을 감안해 넉넉히 모은다
        found = defaultdict(list)
        for i in rng.sample(range(len(texts)), len(texts) // 4):
            for s in re.split(r"(?<=[.!?])\s+|\n+", texts[i].as_py()[:6000]):
                if 30 <= len(s) <= 300:
                    for m in WORD.finditer(s):
                        w = m.group()
                        if w in need and len(found[w]) < 20 and usable(s, m.start(), w):
                            found[w].append((s, m.start()))
        for w, ps in need.items():
            for p in ps:
                if found[w]:
                    ctx[p] = (*rng.choice(found[w]), False)

    # 3. 합성 오타와 비단어. 실제 오타와 같은 빈도 기준으로 '실제로 쓰이는 말'을 거른다
    cand = {}
    seen = set()
    for p in sorted(ctx, key=lambda p: (not ctx[p][2], rng.random())):
        o, w = p
        ks, at = keys(w)
        # 애니매이션/애니매이션이/애니매이션을처럼 같은 오타가 활용형만 바뀌어 나온 것은 하나만 쓴다
        cut = at[min(typos[p][0]["pos"], len(ks) - 1)][0] + 1
        same = (o[:cut], w[:cut]) if cut >= 3 else p
        if w in seen or same in seen:
            continue
        seen |= {w, same}
        cand[p] = ([x for x in L.synth(w, at[min(typos[p][0]["pos"], len(ks) - 1)], rng) if x != o], L.garble(w, rng))
    c = count([shard], frozenset(x for s, g in cand.values() for x in s + g) | frozenset(w for _, w in cand))
    ok = lambda x, w: c[x] * RATIO <= c[w] and not L.is_word(x)
    items = []
    for (o, w), (s, g) in cand.items():
        s, g = [x for x in s if ok(x, w)], [x for x in g if ok(x, w)]
        why["ok" if s and g else "no synthetic form"] += 1
        if not (s and g):
            continue
        text, st, mine = ctx[o, w]
        e = typos[o, w][0]
        ks, at = keys(w)
        items.append({"id": f"R{len(items):04d}", "word": w, "kind": e["kind"], "key": e["pos"], "n_keys": len(ks),
                      "slot1": list(at[min(e["pos"], len(ks) - 1)]), "own_context": mine,
                      "forms": {"clean": w, "real": o, "synth": s[0], "garble": g[0]},
                      "prefix": text[:st], "josa": "", "suffix": text[st + len(w):]})
        if len(items) == a.n_words:
            break
    with open(f"data/stimuli_real_{a.lang}.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(dict(why), "| own sentence", own, "| items", len(items), "with own sentence", sum(i["own_context"] for i in items))
    for lab, d in (("all typos", prof), ("items", pd.DataFrame([{"kind": i["kind"], "key": i["key"], "n_keys": i["n_keys"]} for i in items]))):
        print(lab, len(d), "first key %.1f%%" % (100 * (d.key == 0).mean()), d.kind.value_counts(normalize=True).round(2).to_dict(), "median keys", d.n_keys.median())
    print("  ".join("/".join(i["forms"].values()) for i in items[:45]))


if __name__ == "__main__":
    main()
