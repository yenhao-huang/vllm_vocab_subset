"""Count which tokens English text uses and emit coverage-based keep lists.

Tokenizes mC4 json.gz shards and ranks tokens by occurrence. For each coverage p,
the smallest ranked prefix whose counts reach p of all occurrences is saved.

Usage: get_en_token.py --data DIR --tokenizer TOKENIZER_JSON --out OUT_DIR
                       [--coverage 0.99 0.999 0.9999] [--max-tokens N]
Writes OUT_DIR/{counts.npy, ranked.npy, keep_cov<p>.npy, summary.json}.
"""

import argparse
import glob
import gzip
import json
import os
import time
from collections import Counter
from itertools import chain

import numpy as np
from tokenizers import Tokenizer

from vocab import load_vocab, token_class


def texts(files):
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--coverage", type=float, nargs="*", default=[0.99, 0.999, 0.9999])
    ap.add_argument("--max-tokens", type=int, default=0, help="0 = all")
    ap.add_argument("--batch-docs", type=int, default=2000)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.data, "*.json.gz")))
    assert files, f"no *.json.gz under {a.data}"
    _, toks, special = load_vocab(a.tokenizer)
    tk = Tokenizer.from_file(a.tokenizer)
    counts = np.zeros(len(toks), dtype=np.int64)
    n_docs, t0, batch = 0, time.time(), []

    def flush():
        nonlocal n_docs
        encs = tk.encode_batch(batch, add_special_tokens=False)
        ids = np.fromiter(chain.from_iterable(e.ids for e in encs), dtype=np.int64)
        counts[:] += np.bincount(ids, minlength=len(toks))
        n_docs += len(batch)
        batch.clear()

    for text in texts(files):
        batch.append(text)
        if len(batch) == a.batch_docs:
            flush()
            if a.max_tokens and counts.sum() >= a.max_tokens:
                break
    if batch:
        flush()

    ranked = np.argsort(-counts, kind="stable")
    ranked = ranked[counts[ranked] > 0]
    cum = np.cumsum(counts[ranked])
    os.makedirs(a.out, exist_ok=True)

    def out(name):
        return os.path.join(a.out, name)

    np.save(out("counts.npy"), counts)
    np.save(out("ranked.npy"), ranked)
    coverage = {}
    for p in a.coverage:
        k = int(np.searchsorted(cum, p * cum[-1]) + 1)
        np.save(out(f"keep_cov{str(p).replace('0.', '')}.npy"), np.sort(ranked[:k]))
        by_class = Counter(token_class(toks[i], special) for i in ranked[:k])
        coverage[str(p)] = {"k": k, "by_class": dict(by_class.most_common())}
    summary = {"docs": n_docs, "tokens": int(cum[-1]), "distinct_used": int(ranked.size),
               "seconds": round(time.time() - t0, 1), "coverage": coverage}
    with open(out("summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
