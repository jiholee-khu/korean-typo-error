"""위키백과 두 스냅샷을 비교해 '한 단어만 고친 문장'을 모은다 (사람이 내고 편집자가 고친 오타의 후보).

  python -m src.mine_wiki_typos ko            → data/wiki_edits_ko.jsonl, data/wiki_counts_ko.json (단어 형태의 빈도)
  python -m src.mine_wiki_typos en --old 12 28 --new 6 7 22 23 → data/wiki_edits_en.jsonl  (영어는 커서 일부 파일만)

두 스냅샷은 같은 추출 스크립트(HF wikipedia)로 만든 것이라 표기 정리 방식이 같다.
오타인지 아닌지는 여기서 정하지 않는다. 문장, 고치기 전 단어, 고친 뒤 단어를 그대로 남긴다.
"""
import argparse
import json
import re
from collections import defaultdict
from multiprocessing import Pool

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from .build_real import WORD, count

SNAP = {"ko": (("lcw99/wikipedia-korean-20221001", "data/"), ("wikimedia/wikipedia", "20231101.ko/")),
        "en": (("legacy-datasets/wikipedia", "data/20220301.en/"), ("wikimedia/wikipedia", "20231101.en/"))}
SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def sentences(t):
    return {s.strip() for s in SENT.split(t) if 15 <= len(s.strip()) <= 600}


def edits(old, new):
    """한 단어만 다른 문장 쌍. 짝이 둘 이상이면 버린다."""
    a, b = sentences(old), sentences(new)
    A, B = defaultdict(list), defaultdict(list)
    for src, dst in ((a - b, A), (b - a, B)):
        for s in src:
            w = s.split()
            if 4 <= len(w) <= 80:
                dst[len(w)].append((s, w))
    out = []
    for n, xs in A.items():
        for s, w in xs:
            hit = [(t, v, k) for t, v in B.get(n, ()) if len(k := [i for i in range(n) if w[i] != v[i]]) == 1]
            if len(hit) != 1:
                continue
            t, v, (i,) = hit[0]
            x, y = WORD.findall(w[i]), WORD.findall(v[i])
            if len(x) == len(y) and WORD.sub("", w[i]) == WORD.sub("", v[i]):
                d = [j for j in range(len(x)) if x[j] != y[j]]
                if len(d) == 1:
                    m = list(WORD.finditer(v[i]))[d[0]]
                    st = [z.start() for z in re.finditer(r"\S+", t)][i] + m.start()
                    out.append({"old": x[d[0]], "new": y[d[0]], "text": t, "start": st})
    return out


def _job(p):
    return [{"page": p[0], **e} for e in edits(p[1], p[2])]


def files(lang, which):
    repo, pre = SNAP[lang][which]
    return repo, sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(pre) and f.endswith(".parquet"))


def rows(path):
    for b in pq.ParquetFile(path).iter_batches(256, columns=["id", "text"]):
        yield from zip(b.column(0).to_pylist(), b.column(1).to_pylist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=list(SNAP))
    ap.add_argument("--old", type=int, nargs="*", help="읽을 파일 번호 (없으면 전부). 두 스냅샷 모두 문서 번호 순이다")
    ap.add_argument("--new", type=int, nargs="*")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    get = lambda r, f: hf_hub_download(r, f, repo_type="dataset")
    (r0, f0), (r1, f1) = files(a.lang, 0), files(a.lang, 1)
    f0, f1 = [f0[i] for i in a.old or range(len(f0))], [f1[i] for i in a.new or range(len(f1))]
    new = {}
    for f in f1:
        new.update((i, t) for i, t in rows(get(r1, f)))
    n = k = 0
    with Pool(a.procs) as pool, open(f"data/wiki_edits_{a.lang}.jsonl", "w", encoding="utf-8") as out:
        for f in f0:
            pairs = ((i, t, new.pop(i)) for i, t in rows(get(r0, f)) if i in new and new[i] != t)
            for r in pool.imap_unordered(_job, pairs, 32):
                n += 1
                for e in r:
                    out.write(json.dumps(e, ensure_ascii=False) + "\n")
                    k += 1
            print(f"{f}: changed pages {n}, one-word edits {k}, pages left {len(new)}", flush=True)
            if not new:
                break
    with open(f"data/wiki_edits_{a.lang}.jsonl", encoding="utf-8") as f:
        want = frozenset(x for e in map(json.loads, f) for x in (e["old"], e["new"]))
    with open(f"data/wiki_counts_{a.lang}.json", "w", encoding="utf-8") as f:
        json.dump(count([get(r1, x) for x in f1], want, a.procs), f, ensure_ascii=False)


if __name__ == "__main__":
    main()
