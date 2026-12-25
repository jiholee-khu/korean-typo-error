"""후속 1(경음 통제) 분석.  python -m src.analyze_tense   → outputs/tense_control.csv"""
import argparse
import os

import numpy as np
import pandas as pd

from .analyze import LMS, boot
from .model_utils import load_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/tense")
    ap.add_argument("--stimuli", default="data/stimuli_tense.jsonl")
    ap.add_argument("--out", default="outputs/tense_control.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(2)
    group = pd.Series({i["id"]: i["group"] for i in load_items(a.stimuli)})
    rows = []
    for m in LMS:
        p = f"{a.root}/{m}/lexicon.parquet"
        if not os.path.exists(p):
            continue
        d = pd.read_parquet(p)
        for band, sel in {"1-8": d.layer.between(1, 8), "9-last": d.layer >= 9}.items():
            for met in ("hit", "cos_centered"):
                W = d[sel].groupby(["id", "cond"])[met].mean().unstack().astype(float)
                g = group.reindex(W.index)
                bs, r = {}, {"model": m, "layers": band, "metric": met}
                for k in ("rule", "norule"):
                    w = W[g == k]
                    x = (w.phono - w.phono_ctrl).to_numpy()
                    bs[k] = boot(x[:, None], rng)[:, 0] / len(x)
                    r.update({f"n_{k}": len(x), f"tense_{k}": w.phono.mean(), f"ctrl_{k}": w.phono_ctrl.mean(),
                              f"adv_{k}": x.mean(), f"adv_{k}_lo": np.percentile(bs[k], 2.5),
                              f"adv_{k}_hi": np.percentile(bs[k], 97.5)})
                dd = bs["rule"] - bs["norule"]
                r.update(did=r["adv_rule"] - r["adv_norule"], did_lo=np.percentile(dd, 2.5), did_hi=np.percentile(dd, 97.5))
                rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(a.out, index=False, float_format="%.4g")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
