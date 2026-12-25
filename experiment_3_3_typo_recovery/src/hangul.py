"""한글 자모 연산, 표준발음 기반 '소리 나는 대로 적기', 두벌식 인접키."""
from typing import Dict, List, Optional, Tuple

CHO = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
JUNG = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
JONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
CLUSTERS = set("ㄳㄵㄶㄺㄻㄼㄽㄾㄿㅀㅄ")
SLOTS = [CHO, JUNG, JONG]

Syl = List[str]  # [초성, 중성, 종성]


def is_syllable(ch: str) -> bool:
    return "가" <= ch <= "힣"


def decompose(word: str) -> List[Syl]:
    out = []
    for ch in word:
        i = ord(ch) - 0xAC00
        out.append([CHO[i // 588], JUNG[i % 588 // 28], JONG[i % 28]])
    return out


def compose(syls: List[Syl]) -> str:
    return "".join(
        chr(0xAC00 + CHO.index(c) * 588 + JUNG.index(v) * 28 + JONG.index(t)) for c, v, t in syls
    )


def slot_diff(a: str, b: str) -> List[Tuple[int, int]]:
    """음절 수가 같은 두 단어에서 값이 다른 (음절, 슬롯) 목록."""
    return [(i, s) for i, (x, y) in enumerate(zip(decompose(a), decompose(b)))
            for s in range(3) if x[s] != y[s]]


def coda_class(word: str) -> str:
    """조사 이형태(은/는, 으로/로 …) 선택을 결정하는 받침 부류."""
    t = decompose(word[-1])[0][2]
    return "none" if t == "" else ("ㄹ" if t == "ㄹ" else "C")


def split_syllable(word: str, i: int) -> str:
    """i번째 음절을 호환 자모로 풀어쓴다 (피곤 → 피ㄱㅗㄴ)."""
    return word[:i] + "".join(decompose(word[i])[0]) + word[i + 1:]


# ─── 소리 나는 대로 적기 ───────────────────────────────────────────────────────
_CLASS: Dict[str, str] = {**dict.fromkeys("ㄱㄲㅋ", "ㄱ"), **dict.fromkeys("ㄷㅅㅆㅈㅊㅌ", "ㄷ"),
                          **dict.fromkeys("ㅂㅍ", "ㅂ")}
_ASPIRATE = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅂ": "ㅍ"}
_NASAL = {"ㄱ": "ㅇ", "ㄷ": "ㄴ", "ㅂ": "ㅁ"}
_TENSE = {"ㄱ": "ㄲ", "ㄷ": "ㄸ", "ㅂ": "ㅃ", "ㅅ": "ㅆ", "ㅈ": "ㅉ"}


def pronounce(word: str) -> Optional[Tuple[str, List[str]]]:
    """단어 내부 음운 변동을 표기에 반영한다. (발음 표기, 적용 규칙) 반환.

    표준발음이 규칙만으로 결정되지 않는 단어(ㄴ첨가 가능 환경, ㄹ 뒤 한자어 경음화,
    '-란/-량/-력' 류 ㄴ+ㄹ, 겹받침, ㅎ받침)는 None을 돌려 자극에서 제외한다.
    어말 받침은 뒤 조사에 따라 달라지므로 건드리지 않는다.
    """
    s = decompose(word)
    if any(x[2] in CLUSTERS or x[2] == "ㅎ" for x in s):
        return None
    rules: List[str] = []
    for i in range(len(s) - 1):
        coda, onset, vowel = s[i][2], s[i + 1][0], s[i + 1][1]
        if coda == "":
            continue
        cls = _CLASS.get(coda)
        if onset == "ㅇ":
            if coda == "ㅇ":
                continue
            if vowel in "ㅑㅒㅕㅖㅛㅠ" or (vowel == "ㅣ" and coda in "ㅅㅈㅊㅋㅍ"):
                return None  # ㄴ첨가 가능
            if vowel == "ㅣ" and coda in "ㄷㅌ":
                s[i][2], s[i + 1][0] = "", {"ㄷ": "ㅈ", "ㅌ": "ㅊ"}[coda]
                rules.append("palatalization")
            else:
                s[i][2], s[i + 1][0] = "", coda
                rules.append("liaison")
        elif onset == "ㅎ" and cls:
            s[i][2], s[i + 1][0] = "", "ㅊ" if coda == "ㅈ" else _ASPIRATE[cls]
            rules.append("aspiration")
        elif onset in "ㄴㅁ" and cls:
            s[i][2] = _NASAL[cls]
            rules.append("nasalization")
        elif onset == "ㄹ" and cls:
            s[i][2], s[i + 1][0] = _NASAL[cls], "ㄴ"
            rules.append("nasalization")
        elif onset == "ㄹ" and coda in "ㅁㅇ":
            s[i + 1][0] = "ㄴ"
            rules.append("nasalization")
        elif onset == "ㄹ" and coda == "ㄴ":
            if i + 1 >= 2:
                return None  # 생산량[생산냥] 류
            s[i][2] = "ㄹ"
            rules.append("lateralization")
        elif onset == "ㄴ" and coda == "ㄹ":
            s[i + 1][0] = "ㄹ"
            rules.append("lateralization")
        elif onset in _TENSE and cls:
            s[i + 1][0] = _TENSE[onset]
            rules.append("tensification")
        elif onset in "ㄷㅅㅈ" and coda == "ㄹ":
            return None  # 한자어 경음화(갈등[갈뜽]) 여부가 어휘적
    return compose(s), rules


# ─── 두벌식 인접키 ────────────────────────────────────────────────────────────
_ROWS = ["ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔ", "ㅁㄴㅇㄹㅎㅗㅓㅏㅣ", "ㅋㅌㅊㅍㅠㅜㅡ"]
_OFFSET = [0.0, 0.25, 0.75]
_KEY = {k: (r, c + _OFFSET[r]) for r, row in enumerate(_ROWS) for c, k in enumerate(row)}
_VOWELS = set(JUNG)


def adjacent_keys(jamo: str) -> List[str]:
    """같은 종류(자음/모음)의 물리적 인접키."""
    if jamo not in _KEY:
        return []
    r, c = _KEY[jamo]
    return [k for k, (r2, c2) in _KEY.items()
            if k != jamo and abs(r - r2) <= 1 and abs(c - c2) <= 1.0
            and (k in _VOWELS) == (jamo in _VOWELS)]
