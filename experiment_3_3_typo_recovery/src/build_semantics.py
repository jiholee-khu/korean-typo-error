"""철자 정보가 섞이지 않은 의미 유사도: 한국어 위키백과의 단어 공기(co-occurrence) → PPMI → SVD.

단어를 원자적 ID로만 다루므로 '글자가 비슷해서' 가깝게 나오는 일이 없다 (subword 임베딩을 쓰지 않는 이유).
→ data/semantics.npz (words, vecs, freq)   사용: Semantics("data/semantics.npz").sim("창업자", "창업주")
"""
import argparse
import os
from collections import Counter

import numpy as np

KEEP = ("NNG", "NNP", "VV", "VA", "XR", "MAG")


class Semantics:
    def __init__(self, path="data/semantics.npz"):
        z = np.load(path, allow_pickle=False)
        self.words, self.vecs, self.freq = z["words"], z["vecs"], z["freq"]
        self.ix = {w: i for i, w in enumerate(self.words)}

    def sim(self, a, b):
        return float(self.vecs[self.ix[a]] @ self.vecs[self.ix[b]]) if a in self.ix and b in self.ix else float("nan")

    def nearest(self, w, k=6):
        s = self.vecs @ self.vecs[self.ix[w]]
        return [(str(self.words[i]), round(float(s[i]), 2)) for i in np.argsort(-s)[1:k + 1]]


def texts(n_chars, seed, shard="20231101.ko/train-00000-of-00003.parquet"):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    d = pq.read_table(hf_hub_download("wikimedia/wikipedia", shard, repo_type="dataset"), columns=["text"])["text"]
    n = 0
    for i in np.random.default_rng(seed).permutation(len(d)):
        t = d[int(i)].as_py()[:4000]
        if len(t) < 300:
            continue
        n += len(t)
        yield t
        if n >= n_chars:
            return


def fit(ids, docs, words, a):
    """단어 ID열(ids)과 문서 번호(docs) → PPMI-SVD 벡터를 a.out에 저장"""
    import scipy.sparse as sp
    from sklearn.utils.extmath import randomized_svd
    cnt = np.bincount(ids)
    keep = np.flatnonzero(cnt >= a.min_count)
    remap = np.full(len(cnt), -1, np.int32)
    remap[keep] = np.arange(len(keep))
    m = remap[ids] >= 0
    ids, docs, V = remap[ids][m], docs[m], len(keep)
    C = sp.csr_matrix((V, V), dtype=np.float32)
    for w in range(1, a.window + 1):
        ok = docs[:-w] == docs[w:]
        C = C + sp.csr_matrix((np.ones(ok.sum(), np.float32), (ids[:-w][ok], ids[w:][ok])), shape=(V, V))
    C = (C + C.T).tocoo()
    row = np.asarray(C.sum(1)).ravel()
    ctx = row ** .75                                                    # context distribution smoothing
    pmi = np.log(C.data * ctx.sum() / (row[C.row] * ctx[C.col]))
    p = pmi > 0
    M = sp.csr_matrix((pmi[p], (C.row[p], C.col[p])), shape=(V, V))
    U, S, _ = randomized_svd(M, a.dim, random_state=a.seed)
    X = U * np.sqrt(S)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    np.savez_compressed(a.out, words=words[keep], vecs=X.astype(np.float32), freq=cnt[keep])
    print("tokens", len(ids), "vocab", V)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_chars", type=float, default=1e8)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min_count", type=int, default=30)
    ap.add_argument("--dim", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/semantics.npz")
    a = ap.parse_args()
    from kiwipiepy import Kiwi
    kiwi = Kiwi(num_workers=os.cpu_count())
    vocab, ids, docs = {}, [], []
    for k, toks in enumerate(kiwi.tokenize(texts(a.n_chars, a.seed))):
        for t in toks:
            if t.tag in KEEP:
                ids.append(vocab.setdefault(t.form + ("" if t.tag[0] == "N" else "/" + t.tag), len(vocab)))
                docs.append(k)
    ids, docs = np.asarray(ids, np.int32), np.asarray(docs, np.int32)
    fit(ids, docs, np.array(list(vocab)), a)
    s = Semantics(a.out)
    for w in ("의사", "학교", "음악", "국방", "적자", "창업자"):
        if w in s.ix:
            print(w, s.nearest(w))


if __name__ == "__main__":
    main()
