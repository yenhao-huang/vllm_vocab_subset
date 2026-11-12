"""Build a keep-id list for the vocab-subset plugin.

Base set ("zh"): added/special tokens, byte-fallback tokens, and tokens made only of
Han characters, CJK/fullwidth punctuation, or ASCII non-letters; plus the tokens of
words the chat template makes the model emit ("thought"). --extra unions more id
lists (e.g. English tokens from get_en_token.py); --extra-filter ascii keeps only
their ASCII tokens, since web-crawled English corpora carry foreign-script noise.

Usage: build_keep_ids.py TOKENIZER_JSON OUT_PREFIX [--profile NAME]
                         [--extra IDS.npy ...] [--extra-filter ascii]
Writes OUT_PREFIX.npy (sorted int64 ids) and OUT_PREFIX.json (metadata).
"""

import argparse
import hashlib
import json
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

from vocab import ASCII_CLASSES, ZH_CLASSES, load_vocab, token_class

TEMPLATE_WORDS = ["thought"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer_json")
    ap.add_argument("out_prefix")
    ap.add_argument("--profile", default="zh")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--extra-filter", choices=["none", "ascii"], default="none")
    a = ap.parse_args()

    raw, toks, special = load_vocab(a.tokenizer_json)
    classes = [token_class(t, special) for t in toks]
    keep = {i: c for i, c in enumerate(classes) if c in ZH_CLASSES}
    for w in TEMPLATE_WORDS:
        for i in Tokenizer.from_file(a.tokenizer_json).encode(w, add_special_tokens=False).ids:
            keep.setdefault(i, "template_word")

    extra_meta = {}
    for path in a.extra:
        ids = np.load(path).tolist()
        if a.extra_filter == "ascii":
            ids = [i for i in ids if classes[i] in ASCII_CLASSES]
        before = len(keep)
        for i in ids:
            keep.setdefault(i, "extra")
        extra_meta[path] = {"kept_after_filter": len(ids), "new": len(keep) - before}

    out = np.array(sorted(keep), dtype=np.int64)
    np.save(a.out_prefix + ".npy", out)
    meta = {"profile": a.profile, "kept": int(out.size),
            "kept_pct": round(100 * out.size / len(toks), 2),
            "by_class": dict(Counter(keep.values()).most_common()),
            "extra": extra_meta, "extra_filter": a.extra_filter,
            "tokenizer_sha256": hashlib.sha256(raw).hexdigest()}
    with open(a.out_prefix + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
