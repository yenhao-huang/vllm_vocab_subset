"""Build a plugin vocabulary from a tokenizer and optional gzip JSONL corpus."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from itertools import chain, islice
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders

from vocab import ASCII_CLASSES, ZH_CLASSES, load_vocab, token_class


class english_class:
    def __init__(self, tokenizer, data, coverage=0.99, batch_docs=2000, max_tokens=0):
        if not 0 < coverage <= 1:
            raise ValueError("coverage must be in (0, 1]")
        if batch_docs < 1 or max_tokens < 0:
            raise ValueError("batch_docs must be positive and max_tokens nonnegative")
        self.tokenizer = tokenizer
        self.data = Path(data)
        self.coverage = coverage
        self.batch_docs = batch_docs
        self.max_tokens = max_tokens

    def _texts(self):
        for path in sorted(self.data.glob("*.json.gz")):
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    yield json.loads(line)["text"]

    def count_frequency(self):
        counts = np.zeros(max(self.tokenizer.get_vocab().values()) + 1, dtype=np.int64)
        texts = self._texts()
        total = 0
        while batch := list(islice(texts, self.batch_docs)):
            encodings = self.tokenizer.encode_batch(batch, add_special_tokens=False)
            ids = np.fromiter(chain.from_iterable(e.ids for e in encodings), dtype=np.int64)
            if self.max_tokens:
                ids = ids[:self.max_tokens - total]
            counts += np.bincount(ids, minlength=len(counts))
            total += ids.size
            if self.max_tokens and total >= self.max_tokens:
                break
        if not total:
            raise ValueError(f"No tokens found in {self.data}/*.json.gz")
        return counts

    @staticmethod
    def sort(counts):
        ranked = np.argsort(-counts, kind="stable")
        return ranked[counts[ranked] > 0]

    def filter_by_cumulative(self, counts, ranked):
        cumulative = np.cumsum(counts[ranked])
        size = np.searchsorted(cumulative, self.coverage * cumulative[-1]) + 1
        return ranked[:size]

    def run(self):
        counts = self.count_frequency()
        ranked = self.sort(counts)
        return self.filter_by_cumulative(counts, ranked)


class chinese_class:
    pass


def merge(tokenizer, tokens, special, sources, extra_filter):
    """Keep the existing fixed token classes and union the selected ID lists."""
    # ByteLevel stores UTF-8 bytes as printable characters, including spaces.
    decoder = tokenizer.decoder
    classes = []
    for token in tokens:
        if isinstance(decoder, decoders.ByteLevel) and token not in special:
            if len(token) == 1:
                # Preserve the full byte alphabet, including incomplete UTF-8.
                classes.append("byte")
                continue
            token = decoder.decode([token])
        classes.append(token_class(token, special))
    keep = {i: kind for i, kind in enumerate(classes) if kind in ZH_CLASSES}
    for i in tokenizer.encode("thought", add_special_tokens=False).ids:
        keep.setdefault(i, "template_word")

    extra = {}
    for name, ids in sources.items():
        if extra_filter == "ascii":
            ids = [i for i in ids if classes[i] in ASCII_CLASSES]
        before = len(keep)
        for i in ids:
            keep.setdefault(i, "extra")
        extra[name] = {"kept_after_filter": len(ids), "new": len(keep) - before}

    return np.array(sorted(keep), dtype=np.int64), {
        "by_class": dict(Counter(keep.values()).most_common()),
        "extra": extra,
        "extra_filter": extra_filter,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--data", type=Path, help="Directory of *.json.gz files with a text field")
    parser.add_argument("--out", required=True, help="Output prefix for .npy and .json")
    parser.add_argument("--coverage", type=float, default=0.99)
    parser.add_argument("--batch-docs", type=int, default=2000)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--profile")
    parser.add_argument("--extra", nargs="*", default=[])
    parser.add_argument("--extra-filter", choices=["none", "ascii"], default="none")
    args = parser.parse_args()

    raw, tokens, special = load_vocab(args.tokenizer)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    sources = {}
    if args.data:
        english = english_class(tokenizer, args.data, args.coverage, args.batch_docs, args.max_tokens)
        sources["english"] = english.run()
    for path in args.extra:
        sources[path] = np.load(path)

    ids, metadata = merge(tokenizer, tokens, special, sources, args.extra_filter)
    prefix = args.out.removesuffix(".npy")
    metadata.update(
        profile=args.profile or Path(prefix).name,
        kept=int(ids.size),
        kept_pct=round(100 * ids.size / len(tokens), 2),
        tokenizer_sha256=hashlib.sha256(raw).hexdigest(),
    )
    if args.data:
        metadata["coverage"] = args.coverage
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    np.save(prefix + ".npy", ids)
    report = json.dumps(metadata, indent=2)
    Path(prefix + ".json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
