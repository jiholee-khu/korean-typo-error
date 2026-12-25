"""인과 검증: 오타 입력의 forward 중 레이어 l에서 한 위치의 residual을 clean 것으로 바꾼다.

restoration(l) = 1 - KL(clean || patched_l) / KL(clean || typo)
1에 가까우면 그 레이어 이후에는 이 한 위치만 고쳐도 clean처럼 동작한다는 뜻이다.
site: noun_last = 명사 마지막 토큰, last = 어절 마지막 토큰(대개 조사)
layer 0 = 임베딩 출력, layer l = l번째 블록 출력.
"""
import argparse
import os

import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .model_utils import load, load_items, run_tails, sentence_inputs

CONDS = ["phono", "phono_ctrl", "nonword1", "neighbor"]


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stimuli", default="data/stimuli.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_suffix", type=int, default=12)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--limit", type=int, default=120)
    a = ap.parse_args()
    tok, model = load(a.model)
    blocks = model.model.layers
    layers = sorted(set(range(0, len(blocks) + 1, a.stride)) | {len(blocks)})
    clean_h, patch = {}, {}

    def hook(l):
        def f(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            if patch.get("off"):               # prefix 계산 중
                return out
            if not patch:                      # 1차 forward: clean residual 수집
                clean_h[l] = h[0].clone()
                return out
            h = h.clone()                      # 2차 forward: 배치의 l번째 행만 레이어 l에서 교체
            r = patch["row"][l]
            for src, dst in patch["pos"]:
                h[r, dst] = clean_h[l][src]
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return f

    for l in layers:
        (model.model.embed_tokens if l == 0 else blocks[l - 1]).register_forward_hook(hook(l))
    row = {l: i for i, l in enumerate(layers)}

    def forward(prefix, tails, pid, spec):
        patch.clear()
        patch["off"] = True                    # prefix forward에는 개입하지 않는다
        arm = lambda: (patch.clear(), patch.update(spec))
        return run_tails(model, prefix, tails, pid, before_tails=arm)[1].last_hidden_state

    rows = []
    for it in tqdm(load_items(a.stimuli)[:a.limit], mininterval=20):
        enc, n_suf, _ = sentence_inputs(it, tok, None, a.max_suffix)
        names = ["clean"] + CONDS
        k = enc["clean"]["n_pre"]
        prefix, pid = enc["clean"]["ids"][:k], tok.pad_token_id or 0
        out = forward(prefix, [enc[c]["ids"][k:] for c in names], pid, {})
        lp = {c: F.log_softmax(model.lm_head(out[r, enc[c]["last"] - k:enc[c]["last"] - k + n_suf]).float(), -1)
              for r, c in enumerate(names)}
        P = lp["clean"].exp()

        def kl(x):
            return (P * (lp["clean"] - x)).sum(-1).mean().item()

        ce = enc["clean"]
        for c in CONDS:
            e, p, base = enc[c], enc[c]["last"], kl(lp[c])
            for site in ("noun_last", "last"):
                o = forward(prefix, [e["ids"][k:]] * len(layers), pid,
                            {"row": row, "pos": [(ce[site] - k, e[site] - k)]})[:, p - k:p - k + n_suf]
                for i, l in enumerate(layers):
                    rows.append({"id": it["id"], "cond": c, "site": site, "layer": l, "kl_base": base,
                                 "kl_patched": kl(F.log_softmax(model.lm_head(o[i]).float(), -1)),
                                 "josa_split": e["last"] != e["noun_last"] and ce["last"] != ce["noun_last"]})
    os.makedirs(a.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{a.out_dir}/patching.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
