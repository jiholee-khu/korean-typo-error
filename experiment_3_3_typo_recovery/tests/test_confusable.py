import json
import os

import numpy as np
import pytest

from src.build_confusable import kind, put
from src.hangul import coda_class, decompose, slot_diff

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "stimuli_confusable.jsonl")


@pytest.mark.parametrize("x,y,k", [("ㅐ", "ㅔ", "sound"), ("ㅈ", "ㅊ", "sound"), ("ㅚ", "ㅙ", "sound"), ("ㅣ", "ㅢ", "sound"), ("ㅣ", "ㅔ", "key"),
                                   ("ㅏ", "ㅣ", "key"), ("ㄴ", "ㅇ", "key"), ("ㄱ", "ㅁ", "other"), ("ㅏ", "ㅜ", "other"), ("", "ㄱ", None)])
def test_kind(x, y, k):
    assert kind(x, y) == k == (kind(y, x) if x else None)


def test_put():
    assert put("제목", (0, 1), "ㅐ") == "재목" and put("도시", (1, 0), "ㅈ") == "도지"


@pytest.mark.skipif(not os.path.exists(DATA), reason="자극을 아직 만들지 않음")
def test_both_sides_get_the_same_letter_changes():
    items = [json.loads(x) for x in open(DATA, encoding="utf-8")]
    assert len({i["word"] for i in items}) == len(items)
    for w, t in zip(items[::2], items[1::2]):
        assert w["pair"] == t["pair"] and (w["side"], t["side"]) == ("word", "typo")
        i, s = w["slot1"]
        for it in (w, t):
            f = it["forms"]
            assert len(set(f.values())) == 4 and len({coda_class(v) for v in f.values()}) == 1
            assert [slot_diff(f["clean"], f[c]) for c in ("similar", "random")] == [[(i, s)]] * 2
            assert len(slot_diff(f["clean"], f["unrelated"])) >= 3 and it["prefix"].endswith(" ")
            assert [decompose(f[c])[i][s] for c in ("clean", "similar", "random")] == [w["x"], w["y"], w["z"]]
        assert kind(w["x"], w["y"]) == w["kind"] and kind(w["x"], w["z"]) == "other"


@pytest.mark.parametrize("clean,typo,k", [("세금", "새금", "sound, vowels"), ("단추", "단주", "sound, consonants"), ("단계", "당계", "key"), ("가구", "마구", "other")])
def test_label_of_a_real_typo(clean, typo, k):
    from src.posthoc_confusable import label, pair_of
    assert label(*pair_of(clean, typo)) == k


def test_ratio():
    from src.posthoc_confusable import ratio
    z = np.array([[1., 2.], [2., 2.]])
    est, bs = ratio(z, np.array([[2, 0], [0, 2], [1, 1]]))
    assert est == -.25 and bs.tolist() == [-.5, 0, -.25]
