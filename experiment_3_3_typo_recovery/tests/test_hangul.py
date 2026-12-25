import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pytest
from src.hangul import (adjacent_keys, coda_class, compose, decompose, pronounce, slot_diff,
                        split_syllable)


@pytest.mark.parametrize("w", ["국물", "협력", "값", "뷁", "가", "힣", "의견"])
def test_roundtrip(w):
    assert compose(decompose(w)) == w


@pytest.mark.parametrize("w,p", [
    ("국물", "궁물"), ("협력", "혐녁"), ("신라", "실라"), ("칼날", "칼랄"), ("종로", "종노"),
    ("국민", "궁민"), ("권리", "궐리"), ("축하", "추카"), ("입학", "이팍"), ("학교", "학꾜"),
    ("독립", "동닙"), ("음악", "으막"), ("직업", "지겁"), ("해돋이", "해도지"), ("심리", "심니"),
    ("능력", "능녁"), ("입문", "임문"), ("작년", "장년"), ("거짓말", "거진말"), ("국가", "국까"),
])
def test_pronounce(w, p):
    assert pronounce(w)[0] == p


@pytest.mark.parametrize("w", ["나무", "사람", "영어", "경영"])
def test_pronounce_unchanged(w):
    assert pronounce(w) == (w, [])


@pytest.mark.parametrize("w", ["색연필", "꽃잎", "갈등", "생산량", "닭장", "금융"])
def test_pronounce_undetermined(w):
    assert pronounce(w) is None


def test_slots_and_keys():
    assert slot_diff("국물", "궁물") == [(0, 2)]
    assert split_syllable("피곤", 1) == "피ㄱㅗㄴ"
    assert [coda_class(w) for w in ("나무", "국물", "국민")] == ["none", "ㄹ", "C"]
    assert "ㅈ" in adjacent_keys("ㅂ") and "ㅁ" in adjacent_keys("ㅂ")
    assert all(not (k in "ㅏㅓㅗㅣㅐㅔㅑㅕㅛㅜㅠㅡ") for k in adjacent_keys("ㅎ"))
    for a in "ㅂㅈㄷㄱㅅㅁㄴㅇㄹㅎㅋㅌㅊㅍㅛㅕㅑㅐㅔㅗㅓㅏㅣㅠㅜㅡ":
        assert all(a in adjacent_keys(b) for b in adjacent_keys(a))
