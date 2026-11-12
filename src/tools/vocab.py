"""Shared tokenizer.json helpers: load the vocabulary and classify tokens by script."""

import json
import re
from pathlib import Path

SPACE = "▁"  # SentencePiece word-boundary marker
BYTE_RE = re.compile(r"<0x[0-9A-F]{2}>")
ZH_CLASSES = {"special", "byte", "space", "han", "cjk_punct", "ascii_nonletter"}
ASCII_CLASSES = {"byte", "space", "ascii_letter", "ascii_nonletter"}


def load_vocab(path):
    """Return (raw bytes, id -> token list, set of added/special token strings)."""
    raw = Path(path).read_bytes()
    tj = json.loads(raw)
    vocab = dict(tj["model"]["vocab"])
    vocab.update({a["content"]: a["id"] for a in tj["added_tokens"]})
    toks = [""] * (max(vocab.values()) + 1)
    for tok, i in vocab.items():
        toks[i] = tok
    return raw, toks, {a["content"] for a in tj["added_tokens"]}


def char_class(ch):
    o = ord(ch)
    if o < 0x80:
        return "ascii_letter" if ch.isalpha() else "ascii_nonletter"
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x2A6DF or 0xF900 <= o <= 0xFAFF:
        return "han"
    if (0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF or 0x2000 <= o <= 0x206F
            or 0x3100 <= o <= 0x312F or 0xFE10 <= o <= 0xFE1F or 0xFE30 <= o <= 0xFE4F):
        return "cjk_punct"  # CJK / fullwidth / general punctuation, Bopomofo
    return "other"


def token_class(tok, special):
    if tok in special:
        return "special"
    if BYTE_RE.fullmatch(tok):
        return "byte"
    classes = {char_class(c) for c in tok.replace(SPACE, "")}
    if not classes:
        return "space"
    if classes <= {"ascii_letter", "ascii_nonletter"}:
        return "ascii_letter" if "ascii_letter" in classes else "ascii_nonletter"
    if classes <= {"han", "cjk_punct", "ascii_nonletter"}:
        return "han" if "han" in classes else "cjk_punct"
    return "other"
