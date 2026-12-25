"""행동 지표: 오타 뒤 '동일한' suffix 토큰에 대한 예측이 clean 입력 때와 얼마나 달라지는가.

  KL_j  = KL( p(·|clean 문맥) || p(·|조건 문맥) ),  j = suffix의 j번째 토큰 직전 위치
  dNLL  = suffix NLL(조건) - suffix NLL(clean)
자연 문장에서의 레이어별 어절 표현 거리(raw cosine gap)도 함께 저장한다.
"""
import argparse
import os

import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .model_utils import CONDS, Resplitter, load, load_items, run_tails, sentence_inputs


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stimuli", default="data/stimuli.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_suffix", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    tok, model = load(a.model)
    rs = Resplitter(tok)
    items = load_items(a.stimuli)[:a.limit]
    rows, gaps = [], []
    for it in tqdm(items, mininterval=20):
        enc, n_suf, span = sentence_inputs(it, tok, rs, a.max_suffix)
        meta = [(c, enc[c]) for c in CONDS if c in enc]
        k = enc["clean"]["n_pre"]
        ids, out = run_tails(model, enc["clean"]["ids"][:k], [e["ids"][k:] for _, e in meta],
                             tok.pad_token_id or 0, output_hidden_states=True)
        ref = {}
        for r, (c, e) in enumerate(meta):
            p = e["last"] - k
            lp = F.log_softmax(model.lm_head(out.last_hidden_state[r, p:p + n_suf]).float(), -1)
            tgt = ids[r, p + 1:p + 1 + n_suf]
            nll = -lp.gather(1, tgt[:, None])[:, 0]
            hs = torch.stack([h[r, p] for h in out.hidden_states]).float()
            if c == "clean":
                ref = {"lp": lp, "nll": nll, "hs": hs, "tgt": tgt, "ids": set(span["clean"])}
            assert torch.equal(tgt, ref["tgt"])
            kl = (ref["lp"].exp() * (ref["lp"] - lp)).sum(-1)
            s_ids = set(span[c])
            rows.append({"id": it["id"], "word": it["word"], "cond": c, "form": it["forms"].get(c, it["word"]),
                         "n_span": e["n_span"], "n_span_clean": len(span["clean"]), "n_suffix": n_suf,
                         "token_jaccard": len(s_ids & ref["ids"]) / len(s_ids | ref["ids"]),
                         "kl_first": kl[0].item(), "kl_rest": kl[1:].mean().item(), "kl": kl.mean().item(),
                         "dnll": (nll - ref["nll"]).sum().item()})
            g = 1 - F.cosine_similarity(hs, ref["hs"], dim=-1)
            gaps += [{"id": it["id"], "cond": c, "layer": l, "gap": v} for l, v in enumerate(g.tolist())]
    os.makedirs(a.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{a.out_dir}/behavior.csv", index=False, float_format="%.6g")
    pd.DataFrame(gaps).to_parquet(f"{a.out_dir}/sentence_gaps.parquet", index=False)


if __name__ == "__main__":
    main()
