"""Build a Qwen4 draft shortlist from the checkpoint's byte-level BPE ranks."""

import base64
import sys
from pathlib import Path

import numpy as np

from vocab import char_class

model = Path(sys.argv[1])
keep = []
for line in (model / "tiktoken.model").read_bytes().splitlines():
    encoded, rank = line.split()
    token = base64.b64decode(encoded).decode("utf-8", errors="replace")
    if int(rank) < 65536 or (len(token) == 1 and char_class(token) in {"han", "cjk_punct"}):
        keep.append(int(rank))

np.save(sys.argv[2], np.array(keep, dtype=np.int64))
print(f"Selected {len(keep)} Qwen4 draft tokens")
