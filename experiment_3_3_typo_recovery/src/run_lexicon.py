"""표현 지표: 틀 문장에서 단어 마지막 토큰의 레이어별 표현이 어떤 단어를 가리키는가.

후보 = 모든 자극 단어 + 모든 neighbor(표면이 비슷한 실제 단어). 레이어·틀마다 후보 평균을 빼고
(anisotropy 제거) 코사인 최근접 후보가 원래 단어이면 '식별 성공'.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .model_utils import FRAMES, load, load_items, pad, run_tails

CONDS = ["clean", "phono", "phono_ctrl", "nonword1", "keyb", "split", "neighbor", "unrelated", "unrel_typo"]


@torch.inference_mode()
def encode(tok, model, forms, frame, encoder, bs=96):
    """forms → (n, L+1, d) 단어 마지막 토큰 hidden state."""
    dev = next(model.parameters()).device
    seqs, last = [], []
    for f in forms:
        text = frame[0] + f + (frame[1] if encoder else "")
        enc = tok(text, return_offsets_mapping=True)
        end = len(frame[0]) + len(f)
        k = max(i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s < end)
        seqs.append(enc["input_ids"])
        last.append(k)
    k = 0 if encoder else len(os.path.commonprefix(seqs))   # causal LM: 공통 prefix는 캐시로 공유
    order = np.argsort([len(s) for s in seqs])
    out = None
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        if k:
            hs = run_tails(model, seqs[0][:k], [seqs[i][k:] for i in idx], tok.pad_token_id or 0,
                           output_hidden_states=True)[1].hidden_states
        else:
            ids, mask = pad([seqs[i] for i in idx], tok.pad_token_id or 0, dev)
            hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        pos = torch.tensor([last[i] - k for i in idx], device=dev)
        v = torch.stack([h[torch.arange(len(idx)), pos] for h in hs], 1).float().cpu().numpy()
        if out is None:
            out = np.empty((len(forms),) + v.shape[1:], np.float32)
        out[idx] = v
    return out


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--encoder", action="store_true")
    ap.add_argument("--stimuli", default="data/stimuli.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    tok, model = load(a.model, a.encoder)
    items = load_items(a.stimuli)[:a.limit]
    words = [it["word"] for it in items]
    forms = sorted({f for it in items for f in it["forms"].values() if f})
    fi = {f: i for i, f in enumerate(forms)}
    cands = sorted(set(words) | {it["forms"]["neighbor"] for it in items if it["forms"].get("neighbor")})
    ci = {w: i for i, w in enumerate(cands)}
    rows = []
    for fr, frame in enumerate(tqdm(FRAMES)):
        H = encode(tok, model, forms, frame, a.encoder)                       # (F, L+1, d)
        C = H[[fi[w] for w in cands]]
        mu = C.mean(0, keepdims=True)
        Cu, Hu = unit(C - mu), unit(H - mu)
        raw = unit(H)
        for l in range(H.shape[1]):
            for c in CONDS:
                sel = [k for k, it in enumerate(items) if it["forms"].get(c)]
                if not sel:
                    continue
                q = np.array([fi[items[k]["forms"][c]] for k in sel])
                t = np.array([ci[words[k]] for k in sel])
                w = np.array([fi[words[k]] for k in sel])
                S = Hu[q, l] @ Cu[:, l].T
                own = S[np.arange(len(sel)), t]
                if c == "neighbor":                                            # 자기 자신은 후보에서 제외
                    S[np.arange(len(sel)), [ci[items[k]["forms"][c]] for k in sel]] = -np.inf
                hit = S.argmax(1) == t
                rc = (raw[q, l] * raw[w, l]).sum(-1)
                rows += [(items[k]["id"], fr, l, c, bool(h), float(o), float(r))
                         for k, h, o, r in zip(sel, hit, own, rc)]
    df = pd.DataFrame(rows, columns=["id", "frame", "layer", "cond", "hit", "cos_centered", "cos_raw"])
    df = df.groupby(["id", "layer", "cond"], as_index=False)[["hit", "cos_centered", "cos_raw"]].mean()
    os.makedirs(a.out_dir, exist_ok=True)
    df.astype({"hit": "float32", "cos_centered": "float32", "cos_raw": "float32"}).to_parquet(
        f"{a.out_dir}/lexicon.parquet", index=False)
    print("candidates:", len(cands), "| chance:", round(1 / len(cands), 4))


if __name__ == "__main__":
    main()
