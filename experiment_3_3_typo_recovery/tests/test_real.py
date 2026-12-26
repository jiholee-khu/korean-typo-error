import pytest

from src.build_real import edit, keys, usable
from src.mine_wiki_typos import edits


@pytest.mark.parametrize("typo,word,kind,at", [
    ("대두분의", "대부분의", "substitution", (1, 0)), ("맽었으며", "맺었으며", "substitution", (0, 2)),
    ("ㅂ살아남았고", "살아남았고", "insertion", (0, 0)), ("아록", "알고", "substitution", None),
    ("curretly", "currently", "omission", (5, 0)), ("wirh", "with", "substitution", (2, 0)),
    ("ythem", "them", "insertion", (0, 0)), ("scredits", "credits", "insertion", (0, 0)), ("numebred", "numbered", "transposition", (3, 0))])
def test_edit(typo, word, kind, at):
    b, where = keys(word)
    k = edit(keys(typo)[0], b)
    if at is None:                                               # 키 입력 두 개가 다른 경우 (ㄹㄱㅗ → ㄹㅗㄱ)
        assert k is None or k[0] == "transposition"
    else:
        assert k[0] == kind and where[k[1]] == at


def test_keys_split_compound_jamo():
    assert keys("값이")[0] == list("ㄱㅏㅂㅅㅇㅣ") and keys("왕")[0] == list("ㅇㅗㅏㅇ")
    assert keys("값이")[1] == [(0, 0), (0, 1), (0, 2), (0, 2), (1, 0), (1, 1)]
    assert edit(keys("가나")[0], keys("다라")[0]) is None


def test_edits_finds_the_changed_word():
    old = "이것은 바뀌지 않는 문장이라서 무시된다. 그는 대두분의 시간을 도서관에서 보냈다고 한다."
    new = "이것은 바뀌지 않는 문장이라서 무시된다. 그는 대부분의 시간을 도서관에서 보냈다고 한다."
    (e,) = edits(old, new)
    assert (e["old"], e["new"]) == ("대두분의", "대부분의")
    assert e["text"][e["start"]:e["start"] + 4] == "대부분의"
    assert edits(new, new) == []
    assert edits(new, new.replace("시간을 도서관에서", "돈을 은행에서")) == []     # 두 단어가 바뀐 문장


def test_usable():
    t = "그는 늘 그렇듯이 대부분의 시간을 조용한 도서관에서 보냈다고 한다."
    assert usable(t, t.index("대부분의"), "대부분의")
    assert not usable(t, 0, "그는")
    assert not usable(t.replace(" 대부분의", " (대부분의"), t.index("대부분의") + 1, "대부분의")


@pytest.mark.parametrize("typo,word,lang,why", [
    ("가써", "가서", "ko", "substitution, sounds alike"), ("재료가", "제료가", "ko", "substitution, sounds alike"),
    ("롼경에서는", "환경에서는", "ko", "substitution, neighbouring key"), ("고폐", "개폐", "ko", "substitution, other"),
    ("wirh", "with", "en", "substitution, neighbouring key"), ("seperate", "separate", "en", "substitution, sounds alike"),
    ("wizh", "with", "en", "substitution, other"), ("curretly", "currently", "en", "omission")])
def test_cause(typo, word, lang, why):
    from src.posthoc_real import cause
    assert cause(typo, word, lang) == why
