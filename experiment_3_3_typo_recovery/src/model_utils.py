"""모델 로드, 조건별 입력 구성(토큰 정렬 포함), 배치 forward."""
import json
import random
from typing import Dict, List, Optional

import torch

CONDS = ["clean", "resplit", "phono", "phono_ctrl", "nonword1", "keyb", "split",
         "neighbor", "unrelated", "unrel_typo"]

# 단어 뒤에 공백이 오도록 만든 틀. causal LM은 단어 왼쪽만 보므로 앞부분이 실질 문맥이다.
FRAMES = [("사람들은 ", " 이야기를 했다."), ("그 책에는 ", " 이야기가 나온다."),
          ("오늘 뉴스에서 ", " 소식을 들었다."), ("우리는 어제 ", " 문제를 논의했다.")]


def load(name: str, encoder: bool = False):
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    cls = AutoModel if encoder else AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = cls.from_pretrained(name, dtype=torch.float32).to(dev).eval()
    return tok, model


def load_items(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def word_ids(tok, text: str) -> List[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def _byte_table(tok) -> Dict[bytes, int]:
    """byte-level BPE 어휘를 바이트열 → id로. resplit(강제 재분절)에 사용."""
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    inv = {c: b for b, c in bytes_to_unicode().items()}
    out = {}
    for t, i in tok.get_vocab().items():
        if all(c in inv for c in t):
            out[bytes(inv[c] for c in t)] = i
    return out


class Resplitter:
    """철자는 그대로 두고 토큰 수만 target_n으로 늘린 분절 (단편화만의 비용을 재는 통제)."""

    def __init__(self, tok):
        self.tab = _byte_table(tok)
        self.inv = {i: b for b, i in self.tab.items()}

    def __call__(self, ids: List[int], target_n: int, rng: random.Random) -> Optional[List[int]]:
        pieces = [self.inv.get(i) for i in ids]
        if any(p is None for p in pieces):
            return None
        while len(pieces) < target_n:
            opts = [(k, c) for k, p in enumerate(pieces) for c in range(1, len(p))
                    if p[:c] in self.tab and p[c:] in self.tab]
            if not opts:
                return None
            # 음절 경계(다음 바이트가 UTF-8 선두 바이트)에서 자르는 것을 우선한다.
            nice = [(k, c) for k, c in opts if pieces[k][c] & 0xC0 != 0x80 and pieces[k][:c].strip()]
            k, c = rng.choice(nice or opts)
            pieces[k:k + 1] = [pieces[k][:c], pieces[k][c:]]
        return [self.tab[p] for p in pieces]

    def like(self, ids: List[int], ref: List[int], rng: random.Random) -> Optional[List[int]]:
        """ref(같은 길이의 오타)가 쪼개진 자리와 같은 자리에서 자른다. 그 조각이 어휘에 없으면 토큰 수만 맞춘다."""
        word, cuts, k = b"".join(self.inv[i] for i in ids), [], 0
        for i in ref:
            cuts.append(word[k:k + len(self.inv[i])])
            k += len(self.inv[i])
        if b"".join(cuts) == word and all(c in self.tab for c in cuts):
            return [self.tab[c] for c in cuts]
        return self(ids, len(ref), rng)


# 실제 단어를 짝이 되는 오타와 같은 자리에서 쪼갠 조건 (영어: 실제 단어는 토큰 1개, 오타는 2개 이상이기 때문)
SPLIT_LIKE = {"neighbor_split": "nonword1", "unrelated_split": "unrel_typo"}


def sentence_inputs(item: dict, tok, resplit: Optional[Resplitter], max_suffix: int, splitter: Optional[Resplitter] = None):
    """조건별 {ids, last(어절 마지막 토큰), noun_last, n_span}. suffix 토큰열은 모든 조건에서 동일하다."""
    pre = word_ids(tok, item["prefix"].rstrip(" "))
    suf = word_ids(tok, item["suffix"])[:max_suffix]
    bos = [tok.bos_token_id] if tok.bos_token_id is not None and tok.bos_token_id != tok.eos_token_id \
        and tok("가")["input_ids"][0] == tok.bos_token_id else []
    span = {c: word_ids(tok, " " + f + item["josa"]) for c, f in item["forms"].items() if f}
    if resplit:
        # 비교 대상(nonword1)과 같은 토큰 수. 이미 clean 이하라면 1개만 더 쪼갠다.
        n = max(len(span["nonword1"]), len(span["clean"]) + 1)
        ids = resplit(span["clean"], n, random.Random(item["id"]))
        if ids:
            span["resplit"] = ids
    for c, ref in SPLIT_LIKE.items():
        if c in span:
            span[c] = (splitter or Resplitter(tok)).like(span[c], span[ref], random.Random(item["id"]))
    out = {}
    for c, s in span.items():
        a = len(bos) + len(pre)
        out[c] = {"ids": bos + pre + s + suf, "n_pre": a, "last": a + len(s) - 1, "n_span": len(s)}
        if c != "resplit" and c not in SPLIT_LIKE:  # 명사 마지막 토큰 (조사가 별도 토큰이면 last보다 앞)
            off = tok(" " + item["forms"][c] + item["josa"], add_special_tokens=False,
                      return_offsets_mapping=True)["offset_mapping"]
            end = 1 + len(item["forms"][c])
            out[c]["noun_last"] = a + max(i for i, (b, e) in enumerate(off) if e > b and b < end)
    return out, len(suf), span


def pad(seqs: List[List[int]], pad_id: int, device):
    n = max(map(len, seqs))
    ids = torch.tensor([s + [pad_id] * (n - len(s)) for s in seqs], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in seqs], device=device)
    return ids, mask


def run_tails(model, prefix: List[int], tails: List[List[int]], pad_id: int, before_tails=None, **kw):
    """공통 prefix는 한 번만 계산(KV 캐시)하고 tails를 배치로 이어서 forward한다."""
    dev = next(model.parameters()).device
    cache = model.model(input_ids=torch.tensor([prefix], device=dev), use_cache=True).past_key_values
    cache.batch_repeat_interleave(len(tails))
    if before_tails:
        before_tails()
    ids, mask = pad(tails, pad_id, dev)
    full = torch.cat([torch.ones(len(tails), len(prefix), dtype=mask.dtype, device=dev), mask], 1)
    return ids, model.model(input_ids=ids, attention_mask=full, past_key_values=cache, use_cache=True, **kw)
