"""작은 무작위 초기화 모델로 캐시 경로·재분절·패칭 경로의 정확성을 확인한다 (다운로드는 토크나이저만)."""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from src.model_utils import Resplitter, run_tails, sentence_inputs

ITEM = {"id": "W0", "word": "국물", "prefix": "어제 끓인 김치찌개는 정말 ", "josa": "이", "suffix": " 시원하고 맛있어서 다들 좋아했다.",
        "forms": {"clean": "국물", "phono": "궁물", "nonword1": "국멀", "split": "국ㅁㅜㄹ"}}


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")


def test_inputs_aligned(tok):
    enc, n, span = sentence_inputs(ITEM, tok, Resplitter(tok), 12)
    for c, e in enc.items():
        assert e["ids"][e["last"] + 1:] == enc["clean"]["ids"][enc["clean"]["last"] + 1:]
        assert e["ids"][:e["n_pre"]] == enc["clean"]["ids"][:e["n_pre"]]
    # 재분절: 문자열은 같고 토큰 수만 nonword1에 맞춘다
    assert tok.decode(span["resplit"]) == tok.decode(span["clean"]) == " 국물이"
    assert len(span["resplit"]) == max(len(span["nonword1"]), len(span["clean"]) + 1)
    # clean 전체 토큰열이 원문을 통째로 토크나이즈한 것과 같다
    full = tok(ITEM["prefix"] + "국물이" + ITEM["suffix"])["input_ids"]
    assert enc["clean"]["ids"] == full[:len(enc["clean"]["ids"])]


def test_cached_forward_equals_full(tok):
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                     num_attention_heads=4, num_key_value_heads=2, head_dim=8)).eval()
    enc, _, _ = sentence_inputs(ITEM, tok, Resplitter(tok), 12)
    k = enc["clean"]["n_pre"]
    with torch.inference_mode():
        _, out = run_tails(m, enc["clean"]["ids"][:k], [e["ids"][k:] for e in enc.values()], 0)
        for r, e in enumerate(enc.values()):
            ref = m.model(input_ids=torch.tensor([e["ids"]])).last_hidden_state[0, k:]
            assert torch.allclose(out.last_hidden_state[r, :len(ref)], ref, atol=1e-5)
