"""후속 통제: 경음 표기의 이점이 '발음이 같아서'인지 '평음-경음 글자가 비슷해서'인지 가른다.

  rule    학교 → 학꾜   표준발음과 같다 (본 자극 중 경음화 1개, 마지막 음절만 바뀐 단어)
  norule  사고 → 사꼬   받침 없는 음절 뒤라 표준발음이 아니다. 자모 변화(평음→경음)는 똑같다
두 그룹 모두 phono = 경음으로 바꾼 표기, phono_ctrl = 같은 초성을 무작위 자모로 바꾼 비단어.
→ data/stimuli_tense.jsonl   (src.run_lexicon에 그대로 넣는다)
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

from .build_stimuli import Builder, Sents, load_texts, scan
from .hangul import _TENSE, compose, decompose, pronounce, slot_diff
from .model_utils import load_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stimuli", default="data/stimuli.jsonl")
    ap.add_argument("--n_contexts", type=int, default=20000)
    ap.add_argument("--min_freq", type=int, default=8)
    ap.add_argument("--min_syl", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/stimuli_tense.jsonl")
    a = ap.parse_args()
    from kiwipiepy import Kiwi
    kiwi = Kiwi(num_workers=os.cpu_count())
    nouns, forms, syl, _ = scan(load_texts(a.n_contexts, a.seed), Sents(kiwi))
    rng = random.Random(a.seed)
    b = Builder(nouns, forms, syl, kiwi, a.min_freq, a.min_syl, rng)

    rule = []
    for it in load_items(a.stimuli):
        w, p = it["word"], it["forms"]["phono"]
        if it["rules"] == ["tensification"] and slot_diff(w, p) == [(len(w) - 1, 0)]:
            rule.append({"id": "R" + it["id"], "group": "rule", "word": w, "freq": it["freq"],
                         "forms": {"clean": w, "phono": p, "phono_ctrl": it["forms"]["phono_ctrl"]}})

    pool = defaultdict(list)
    for w in sorted(b.lex):
        d = decompose(w)
        if d[-1][0] not in _TENSE or d[-2][2]:
            continue
        pr = pronounce(w)
        if pr is None or pr[1]:
            continue
        slot = (len(w) - 1, 0)
        t = decompose(w)
        t[-1][0] = _TENSE[t[-1][0]]
        t = compose(t)
        if not (b.is_nonword(t) and b.attested(t)):
            continue
        ctrl = b.substitute(w, [slot], w, [t])
        if ctrl:
            pool[(len(w), d[-1][0])].append((w, t, ctrl))
    # 음절 수 × 원래 초성을 rule 그룹과 같은 비율로 맞춘다. 모자라면 있는 만큼만 쓴다.
    norule = []
    for key, n in sorted(Counter((len(i["word"]), decompose(i["word"])[-1][0]) for i in rule).items()):
        rng.shuffle(pool[key])
        print(key, "need", n, "have", len(pool[key]))
        for w, t, c in pool[key][:n]:
            norule.append({"id": f"N{len(norule):04d}", "group": "norule", "word": w, "freq": b.lex[w],
                           "forms": {"clean": w, "phono": t, "phono_ctrl": c}})
    with open(a.out, "w", encoding="utf-8") as f:
        for it in rule + norule:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    for g, x in (("rule", rule), ("norule", norule)):
        fr = sorted(i["freq"] for i in x)
        print(g, len(x), "median freq", fr[len(fr) // 2], [tuple(i["forms"].values()) for i in x[:12]])


if __name__ == "__main__":
    main()
