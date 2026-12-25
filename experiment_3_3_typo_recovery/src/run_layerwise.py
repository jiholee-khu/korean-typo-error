"""후속 2 행동 지표를 레이어 하나씩 메모리에 올려 계산한다 (15GB RAM CPU에서 8B 모델 실행용).

한 단어의 모든 조건을 [prefix][조건1 꼬리][조건2 꼬리]... 한 시퀀스로 묶고, 각 꼬리는 prefix와 자기 자신만 보도록
마스크와 position을 준다. run_behavior(조건별 forward)와 같은 값을 낸다: tests/test_layerwise.py
"""
import argparse
import glob
import os
import time

import pandas as pd
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .model_utils import SPLIT_LIKE, Resplitter, load_items, sentence_inputs


class Weights:
    def __init__(self, name):
        if not os.path.isdir(name):
            from huggingface_hub import snapshot_download
            name = snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt"])
        self.path, self.files = name, {}
        for f in sorted(glob.glob(f"{name}/*.safetensors")):
            with safe_open(f, "pt") as h:
                self.files.update({k: f for k in h.keys()})

    def get(self, prefix):
        out = {}
        for k, f in self.files.items():
            if k.startswith(prefix):
                with safe_open(f, "pt") as h:
                    out[k[len(prefix):]] = h.get_tensor(k).float()
        return out


def pack(enc, conds):
    """→ ids, position_ids, 허용 마스크, 조건별 (last 위치)"""
    k = enc["clean"]["n_pre"]
    ids, pos = list(enc["clean"]["ids"][:k]), list(range(k))
    seg, last = [-1] * k, {}
    for s, c in enumerate(conds):
        tail = enc[c]["ids"][k:]
        last[c] = len(ids) + enc[c]["last"] - k
        ids += tail
        pos += range(k, k + len(tail))
        seg += [s] * len(tail)
    seg, i = torch.tensor(seg), torch.arange(len(ids))
    allow = (i[:, None] >= i[None]) & ((seg[None] == -1) | (seg[None] == seg[:, None]))
    return ids, pos, allow, last


def batches(packed, max_cells):
    order, cur = sorted(range(len(packed)), key=lambda i: len(packed[i][0])), []
    for i in order:
        if cur and (len(cur) + 1) * len(packed[i][0]) > max_cells:
            yield cur
            cur = []
        cur.append(i)
    if cur:
        yield cur


@torch.inference_mode()
def run(name, items, conds, max_suffix=12, max_cells=3000, log=print, lens=None):
    """lens: 리스트를 주면 레이어별 단어 식별 기록(retrieve 참고)을 여기에 채운다."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    W = Weights(name)
    tok, cfg = AutoTokenizer.from_pretrained(W.path), AutoConfig.from_pretrained(W.path)
    cfg._attn_implementation = "sdpa"
    assert not getattr(cfg, "use_sliding_window", False)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    rotary = type(model.model.rotary_emb)(cfg)                 # inv_freq는 가중치 파일에 없으므로 CPU에서 만든다

    rs = Resplitter(tok) if set(conds) & set(SPLIT_LIKE) else None
    encs = [sentence_inputs(it, tok, None, max_suffix, rs) for it in items]
    packed = [pack(e[0], conds) for e in encs]
    B = []
    emb = W.get("model.embed_tokens.")["weight"]
    for idx in batches(packed, max_cells):
        T = max(len(packed[i][0]) for i in idx)
        ids, pos = torch.zeros(len(idx), T, dtype=torch.long), torch.zeros(len(idx), T, dtype=torch.long)
        mask = torch.eye(T, dtype=torch.bool).repeat(len(idx), 1, 1)   # 패딩 행이 전부 False면 NaN이 되므로 대각은 True
        for r, i in enumerate(idx):
            n = len(packed[i][0])
            ids[r, :n], pos[r, :n] = torch.tensor(packed[i][0]), torch.tensor(packed[i][1])
            mask[r, :n, :n] = packed[i][2]
        h = F.embedding(ids, emb)
        B.append({"idx": idx, "ids": ids, "h": h, "pos": pos, "mask": mask[:, None], "rot": rotary(h, pos)})
    look = None
    if lens is not None:                                       # 원래 단어·이웃·무관한 단어가 모두 토큰 1개인 단어만
        keys = ["clean", "neighbor", "unrelated"]
        look = {i: torch.tensor([e[2][k][0] for k in keys]) for i, e in enumerate(encs) if all(len(e[2][k]) == 1 for k in keys)}
        E = F.normalize(emb, dim=-1)
    tied = cfg.tie_word_embeddings or "lm_head.weight" not in W.files
    head = emb if tied else None
    if not tied:
        del emb
    gaps, t0 = [], time.time()

    def record(l, norm=None):
        for b in B:
            for r, i in enumerate(b["idx"]):
                v = b["h"][r, [packed[i][3][c] for c in conds]]
                v = norm(v) if norm else v
                g = 1 - F.cosine_similarity(v, v[:1], dim=-1)
                gaps.extend({"id": items[i]["id"], "cond": c, "layer": l, "gap": x} for c, x in zip(conds, g.tolist()))

    def retrieve(l, norm=None):
        """단어 마지막 토큰의 표현에서 가장 가까운(코사인) 입력 임베딩을 어휘 전체에서 찾는다 (Kaplan et al. 2024의 방식)."""
        if not look:
            return
        cs = [c for c in ("nonword1", "unrel_typo", "neighbor_split") if c in conds]
        at = [(b, r, i) for b in B for r, i in enumerate(b["idx"]) if i in look]
        v = torch.stack([b["h"][r, packed[i][3][c]] for b, r, i in at for c in cs])
        sim = F.normalize(norm(v) if norm else v, dim=-1) @ E.T
        top = sim.argmax(-1)
        for k, (i, c) in enumerate((i, c) for _, _, i in at for c in cs):
            t = look[i]
            lens.append({"id": items[i]["id"], "cond": c, "layer": l, "top1": top[k].item(),
                         **{f"is_{q}": int(top[k] == t[j]) for j, q in enumerate(keys)},
                         **{f"cos_{q}": sim[k, t[j]].item() for j, q in enumerate(keys)}})

    record(0)
    retrieve(0)
    L = cfg.num_hidden_layers
    for l in range(L):
        layer = model.model.layers[l]
        layer.load_state_dict(W.get(f"model.layers.{l}."), strict=True, assign=True)
        layer.eval()
        for b in B:
            out = layer(b["h"], attention_mask=b["mask"], position_ids=b["pos"], position_embeddings=b["rot"])
            b["h"] = out[0] if isinstance(out, tuple) else out
        layer.to("meta")
        if l < L - 1:
            record(l + 1)
            retrieve(l + 1)
        if l in (0, 1) or (l + 1) % 4 == 0:
            log(f"layer {l + 1}/{L}  {time.time() - t0:.0f}s", flush=True)
    norm = model.model.norm
    norm.load_state_dict(W.get("model.norm."), strict=True, assign=True)
    retrieve(L, norm)
    if lens is not None:
        del E
    record(L, norm)                                              # HF hidden_states의 마지막 항목은 norm을 거친 값이다
    if head is None:
        head = W.get("lm_head.")["weight"]

    rows, pair = [], []
    for b in B:
        for r, i in enumerate(b["idx"]):
            n, span = encs[i][1], encs[i][2]
            at = torch.stack([torch.arange(packed[i][3][c], packed[i][3][c] + n) for c in conds])
            lp = F.log_softmax(norm(b["h"][r, at]) @ head.T, -1)                     # (조건, 위치, 어휘)
            tgt = b["ids"][r, at + 1]
            assert (tgt == tgt[:1]).all()
            nll = -lp.gather(2, tgt[..., None])[..., 0].sum(1)
            p, c0 = lp.exp(), conds.index("clean")
            kl = (p[c0] * (lp[c0] - lp)).sum(-1)
            for j, c in enumerate(conds):
                rows.append({"id": items[i]["id"], "word": items[i]["word"], "cond": c, "form": items[i]["forms"][c],
                             "n_span": len(span[c]), "n_suffix": n, "kl_first": kl[j, 0].item(),
                             "kl_rest": kl[j, 1:].mean().item(), "kl": kl[j].mean().item(),
                             "dnll": (nll[j] - nll[c0]).item()})
                for q in range(j + 1, len(conds)):
                    lm = ((p[j] + p[q]) / 2).clamp_min(1e-45).log()
                    js = .5 * (p[j] * (lp[j] - lm)).sum(-1) + .5 * (p[q] * (lp[q] - lm)).sum(-1)
                    pair.append({"id": items[i]["id"], "a": c, "b": conds[q], "js": js.mean().item()})
    log(f"done {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(pair), pd.DataFrame(gaps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stimuli", default="data/stimuli_lexicality.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--conds", nargs="+", default=["clean", "nonword1", "neighbor", "unrelated", "unrel_typo"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--lens", action="store_true", help="레이어별 단어 식별도 기록 (영어 실험)")
    a = ap.parse_args()
    lens = [] if a.lens else None
    d, p, g = run(a.model, load_items(a.stimuli)[:a.limit], a.conds, lens=lens)
    os.makedirs(a.out_dir, exist_ok=True)
    if a.lens:
        pd.DataFrame(lens).to_parquet(f"{a.out_dir}/retrieval.parquet", index=False)
    g.to_parquet(f"{a.out_dir}/sentence_gaps.parquet", index=False)
    p.to_csv(f"{a.out_dir}/pair_js.csv", index=False, float_format="%.6g")
    d.to_csv(f"{a.out_dir}/behavior.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
