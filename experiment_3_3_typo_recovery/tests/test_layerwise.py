"""레이어 단위·묶음 실행(run_layerwise)이 조건별 전체 forward와 같은 값을 내는지 작은 무작위 모델로 확인한다."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
from src.model_utils import sentence_inputs
from src.run_layerwise import run

F1 = {"clean": "국물", "nonword1": "국멀", "neighbor": "국민", "unrelated": "바다", "unrel_typo": "바더"}
F2 = {"clean": "학교", "nonword1": "학뇨", "neighbor": "학비", "unrelated": "소금", "unrel_typo": "소둠"}
ITEMS = [{"id": "A", "word": "국물", "prefix": "어제 끓인 김치찌개는 정말 ", "josa": "이", "forms": F1,
          "suffix": " 시원하고 맛있어서 다들 좋아했다."},
         {"id": "B", "word": "학교", "prefix": "그날 ", "josa": "에서", "forms": F2, "suffix": " 만난 친구는 지금도 가끔 연락한다."}]
KW = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=8)


@pytest.mark.parametrize("cls,cfg,tied", [(Qwen3ForCausalLM, Qwen3Config, True), (LlamaForCausalLM, LlamaConfig, False)])
def test_layerwise_equals_full(tmp_path, cls, cfg, tied):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    torch.manual_seed(0)
    m = cls(cfg(vocab_size=len(tok), tie_word_embeddings=tied, **KW)).eval()
    m.save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    conds = list(F1)
    d, pair, gaps = run(str(tmp_path), ITEMS, conds, log=lambda *a, **k: None)
    d, gaps = d.set_index(["id", "cond"]), gaps.set_index(["id", "cond", "layer"]).gap
    for it in ITEMS:
        enc, n, _ = sentence_inputs(it, tok, None, 12)
        lp, hs = {}, {}
        for c in conds:
            with torch.inference_mode():
                o = m(torch.tensor([enc[c]["ids"]]), output_hidden_states=True)
            p = enc[c]["last"]
            lp[c] = F.log_softmax(o.logits[0, p:p + n], -1)
            hs[c] = torch.stack([h[0, p] for h in o.hidden_states])
        for c in conds:
            kl = (lp["clean"].exp() * (lp["clean"] - lp[c])).sum(-1).mean().item()
            assert abs(kl - d.kl[it["id"], c]) < 1e-5
            g = 1 - F.cosine_similarity(hs[c], hs["clean"], dim=-1)
            assert torch.allclose(g, torch.tensor(gaps[it["id"], c].sort_index().tolist()), atol=1e-5)
        a, b = lp["nonword1"], lp["neighbor"]
        mix = ((a.exp() + b.exp()) / 2).log()
        js = (.5 * (a.exp() * (a - mix)).sum(-1) + .5 * (b.exp() * (b - mix)).sum(-1)).mean().item()
        got = pair[(pair.id == it["id"]) & (pair.a == "nonword1") & (pair.b == "neighbor")].js.item()
        assert abs(js - got) < 1e-5


def test_retrieval_matches_direct_computation(tmp_path):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    torch.manual_seed(1)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), tie_word_embeddings=False, **KW)).eval()
    m.save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    f = {"clean": "house", "nonword1": "houke", "neighbor": "horse", "unrelated": "party", "unrel_typo": "parky"}
    it = {"id": "E", "word": "house", "prefix": "They walked back to the ", "josa": "", "forms": f,
          "suffix": " before the rain started to fall."}
    long = dict(it, id="M", forms=dict(f, neighbor="hoqzse"))          # 이웃이 토큰 여러 개 → 식별 대상에서 제외
    lens = []
    run(str(tmp_path), [it, long], list(f), log=lambda *a, **k: None, lens=lens)
    assert {r["id"] for r in lens} == {"E"} and len(lens) == 2 * 4
    enc, _, _ = sentence_inputs(it, tok, None, 12)
    E = F.normalize(m.model.embed_tokens.weight.detach(), dim=-1)
    want = {c: tok(" " + f[c], add_special_tokens=False)["input_ids"][0] for c in ("clean", "neighbor", "unrelated")}
    for r in lens:
        with torch.inference_mode():
            hs = m(torch.tensor([enc[r["cond"]]["ids"]]), output_hidden_states=True).hidden_states
        sim = E @ F.normalize(hs[r["layer"]][0, enc[r["cond"]]["last"]], dim=-1)
        assert r["top1"] == sim.argmax().item()
        for c, t in want.items():
            assert abs(r[f"cos_{c}"] - sim[t].item()) < 1e-5 and r[f"is_{c}"] == int(r["top1"] == t)


@pytest.mark.parametrize("name", ["Qwen/Qwen3-0.6B", "kakaocorp/kanana-1.5-2.1b-base"])
def test_real_words_are_cut_where_the_typo_is_cut(name):
    tok = AutoTokenizer.from_pretrained(name)
    f = {"clean": "patrol", "nonword1": "patrot", "neighbor": "patron", "unrelated": "suburb", "unrel_typo": "suburn",
         "neighbor_split": "patron", "unrelated_split": "suburb"}
    it = {"id": "S", "word": "patrol", "prefix": "Officers may still direct the wear of ", "josa": "", "forms": f,
          "suffix": " caps in these units."}
    enc, _, span = sentence_inputs(it, tok, None, 12)
    for c, ref in (("neighbor_split", "nonword1"), ("unrelated_split", "unrel_typo")):
        assert tok.decode(span[c]) == " " + f[c]                       # 철자는 그대로
        assert len(span[c]) == len(span[ref]) > len(span[c[:-6]]) == 1  # 토큰 수는 오타와 같다
        assert enc[c]["last"] == enc[ref]["last"]
    assert [len(tok.decode([i])) for i in span["neighbor_split"]] == [len(tok.decode([i])) for i in span["nonword1"]]
