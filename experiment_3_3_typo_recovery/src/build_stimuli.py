"""KLUE 문장에서 단어 내(within-word) 통제 자극을 만든다.  → data/stimuli.jsonl

한 단어가 아래 모든 조건을 가진다. (설계 근거는 README 참고)
  clean        원문
  phono        소리 나는 대로 적기                          국물→궁물
  phono_ctrl   phono와 같은 슬롯·같은 편집 수의 무작위 자모
  neighbor     자모 1개 차이의 '실제 다른 단어'
  nonword1     neighbor와 같은 슬롯을 바꾼 비단어
  keyb         neighbor와 같은 슬롯의 두벌식 인접키 비단어  (불가능하면 null)
  split        한 음절 자모 분리                            피곤→피ㄱㅗㄴ
  unrelated    자모 3개 이상 다른, 음절 수·빈도가 비슷한 단어
  unrel_typo   unrelated에 자모 1개 오타를 낸 비단어
"""
import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict

from .hangul import (SLOTS, adjacent_keys, coda_class, compose, decompose, is_syllable, pronounce,
                     slot_diff, split_syllable)

JOSA = {"JKS", "JKC", "JKG", "JKO", "JKB", "JX", "JC"}


def load_texts(n_contexts: int, seed: int):
    from datasets import load_dataset
    ctx = sorted(set(load_dataset("klue/klue", "mrc", split="train")["context"]))
    random.Random(seed).shuffle(ctx)
    dp = [s for s in load_dataset("klue/klue", "dp", split="train")["sentence"]]
    return ctx[:n_contexts] + dp


def scan(texts, kiwi):
    """명사 빈도, 전체 형태 집합, 음절 빈도, 자모 슬롯 분포, 후보 문장을 수집."""
    nouns, forms, syl = Counter(), Counter(), Counter()
    cand = defaultdict(list)
    for sents in kiwi.analyze_sents(texts):
        for text, tokens in sents:
            syl.update(ch for ch in text if is_syllable(ch))
            words, pos = [], 0
            for w in text.split(" "):
                words.append((pos, pos + len(w)))
                pos += len(w) + 1
            start2word = {a: i for i, (a, _) in enumerate(words)}
            for k, t in enumerate(tokens):
                forms[t.form] += 1
                if t.tag != "NNG" or not (2 <= len(t.form) <= 3) or not all(map(is_syllable, t.form)):
                    continue
                nouns[t.form] += 1
                a = t.start
                if not (40 <= len(text) <= 160) or a not in start2word or text[a:a + t.len] != t.form:
                    continue
                wi = start2word[a]
                b = words[wi][1]
                rest = [x for x in tokens[k + 1:] if x.start < b]
                if wi < 3 or len(words) - wi - 1 < 5 or b == a + t.len:
                    continue
                if not all(x.tag in JOSA for x in rest) or not all(map(is_syllable, text[a:b])):
                    continue
                if text.count(t.form) == 1 and "\n" not in text:
                    cand[t.form].append((text, a, b))
    return nouns, forms, syl, cand


class Sents:
    """Kiwi 문장 분리를 배치 멀티스레드로 돌리고 문장 기준 오프셋으로 되돌린다."""

    def __init__(self, kiwi):
        self.kiwi = kiwi

    def analyze_sents(self, texts):
        class T:
            __slots__ = ("form", "tag", "start", "len")

        for text, toks in zip(texts, self.kiwi.tokenize(texts)):
            groups = defaultdict(list)
            for t in toks:
                groups[t.sent_position].append(t)
            sents = []
            for g in groups.values():
                a, b = g[0].start, g[-1].start + g[-1].len
                out = []
                for t in g:
                    x = T()
                    x.form, x.tag, x.start, x.len = t.form, t.tag, t.start - a, t.len
                    out.append(x)
                sents.append((text[a:b], out))
            yield sents


class Builder:
    def __init__(self, nouns, forms, syl, kiwi, min_freq, min_syl, rng):
        # 단독으로 넣어도 한 개의 일반명사로 분석되는 형태만 '실제 단어'로 인정 (분석 오류 제거)
        ws = [w for w, f in nouns.items() if f >= min_freq]
        ok = [len(t) == 1 and t[0].tag == "NNG" for t in kiwi.tokenize(ws)]
        self.lex = {w: nouns[w] for w, k in zip(ws, ok) if k}
        self.forms, self.syl, self.kiwi, self.min_syl, self.rng = forms, syl, kiwi, min_syl, rng
        self.slot_freq = [Counter(), Counter(), Counter()]
        for ch, f in syl.items():
            for s, j in enumerate(decompose(ch)[0]):
                self.slot_freq[s][j] += f
        self.by_key = defaultdict(list)
        for w in self.lex:
            for i, sy in enumerate(decompose(w)):
                for s in range(3):
                    d = decompose(w)
                    d[i][s] = "*"
                    self.by_key[(i, s, str(d))].append(w)

    def is_nonword(self, w):
        return not self.forms.get(w, 0) and self.is_nonword_shape(w)

    def is_nonword_shape(self, w):
        t = self.kiwi.tokenize(w)
        if len(t) == 1:
            return t[0].tag not in ("NNG", "NNP", "NNB", "NP", "NR", "MAG", "MM", "IC")
        return not (t[0].tag[0] == "V" and t[1].tag[0] == "E")   # 용언 활용형(적다, 보자 …) 제외

    def attested(self, w):
        return all(self.syl.get(ch, 0) >= self.min_syl for ch in w)

    def substitute(self, base, slots, ref, avoid, choices=None, tries=60):
        """base의 slots를 무작위(빈도 가중) 자모로 바꾼 비단어. avoid 단어들의 슬롯값은 피한다."""
        bd, ad = decompose(base), [decompose(a) for a in avoid]
        for _ in range(tries):
            d = decompose(base)
            for i, s in slots:
                ban = {bd[i][s]} | {a[i][s] for a in ad}
                pool = [j for j in (choices or SLOTS[s]) if j not in ban and self.slot_freq[s][j] > 0]
                if not pool:
                    return None
                d[i][s] = self.rng.choices(pool, [self.slot_freq[s][j] for j in pool])[0]
            w = compose(d)
            if coda_class(w) == coda_class(base) and self.attested(w) and self.is_nonword(w):
                p, q = pronounce(w), pronounce(ref)
                if p is None or q is None or p[0] != q[0]:
                    return w
        return None

    def neighbors(self, w):
        out = []
        for i in range(len(w)):
            for s in range(3):
                d = decompose(w)
                d[i][s] = "*"
                out += [(x, (i, s)) for x in self.by_key[(i, s, str(d))]
                        if x != w and coda_class(x) == coda_class(w)]
        return out

    def build(self, w):
        pr = pronounce(w)
        if pr is None or not pr[1]:
            return None
        phono, rules = pr
        if not (self.is_nonword(phono) and self.attested(phono)):
            return None
        slots = slot_diff(w, phono)
        ctrl = self.substitute(w, slots, w, [phono])
        nb = self.neighbors(w)
        if ctrl is None or not nb:
            return None
        self.rng.shuffle(nb)
        for neighbor, slot in nb:
            nonword = self.substitute(w, [slot], w, [neighbor])
            if nonword and nonword != phono:
                break
        else:
            return None
        i, s = slot
        keyb = self.substitute(w, [slot], w, [neighbor, nonword],
                               choices=adjacent_keys(decompose(w)[i][s]) or [None]) if s != 2 or decompose(w)[i][s] else None
        lf = math.log(self.lex[w])
        pool = [u for u in self.lex if len(u) == len(w) and coda_class(u) == coda_class(w)
                and len(slot_diff(u, w)) >= 3 and not set(u) & set(w) and abs(math.log(self.lex[u]) - lf) < 0.5]
        self.rng.shuffle(pool)
        for u in pool[:20]:
            uslot = (self.rng.randrange(len(u)), self.rng.randrange(2))
            ut = self.substitute(u, [uslot], u, [])
            if ut:
                break
        else:
            return None
        return {"word": w, "rules": rules, "n_edit_phono": len(slots), "slot1": list(slot),
                "freq": self.lex[w], "freq_neighbor": self.lex[neighbor], "freq_unrelated": self.lex[u],
                "forms": {"clean": w, "phono": phono, "phono_ctrl": ctrl, "neighbor": neighbor,
                          "nonword1": nonword, "keyb": keyb,
                          "split": split_syllable(w, self.rng.randrange(len(w))),
                          "unrelated": u, "unrel_typo": ut}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_contexts", type=int, default=20000)
    ap.add_argument("--n_words", type=int, default=400)
    ap.add_argument("--min_freq", type=int, default=8)
    ap.add_argument("--min_syl", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/stimuli.jsonl")
    a = ap.parse_args()
    from kiwipiepy import Kiwi
    kiwi = Kiwi(num_workers=os.cpu_count())
    nouns, forms, syl, cand = scan(load_texts(a.n_contexts, a.seed), Sents(kiwi))
    rng = random.Random(a.seed)
    b = Builder(nouns, forms, syl, kiwi, a.min_freq, a.min_syl, rng)
    words = sorted(w for w in b.lex if cand.get(w))
    rng.shuffle(words)
    items, reasons = [], Counter()
    for w in words:
        it = b.build(w)
        reasons["ok" if it else "reject"] += 1
        if it is None:
            continue
        text, s, e = rng.choice(sorted(set(cand[w])))
        it.update(id=f"W{len(items):04d}", prefix=text[:s], josa=text[s + len(w):e], suffix=text[e:])
        items.append(it)
        if len(items) >= a.n_words:
            break
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"lexicon={len(b.lex)} candidates={len(words)} {dict(reasons)} items={len(items)}")
    print("keyb available:", sum(bool(i["forms"]["keyb"]) for i in items))
    print("rules:", Counter(r for i in items for r in set(i["rules"])))
    print("phono edits:", Counter(i["n_edit_phono"] for i in items))


if __name__ == "__main__":
    main()
