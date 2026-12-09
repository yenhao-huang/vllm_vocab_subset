"""subset_logits equals the full LogitsProcessor math on kept ids and is -inf elsewhere."""

import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from plugin.core import subset_logits  # noqa: E402

VOCAB, HIDDEN = 4096, 256


def check(device, dtype, n, soft_cap, scale):
    g = torch.Generator().manual_seed(0)
    weight = torch.randn(VOCAB, HIDDEN, generator=g).to(device, dtype)
    hidden = torch.randn(n, HIDDEN, generator=g).to(device, dtype)
    keep = torch.unique(torch.randint(0, VOCAB, (900,), generator=g)).to(device)

    full = torch.nn.functional.linear(hidden, weight)
    if soft_cap is not None:
        full = torch.tanh(full / soft_cap) * soft_cap
    full = full * scale
    out = subset_logits(hidden, weight[keep].contiguous(), keep, VOCAB, soft_cap, scale)

    assert out.shape == (n, VOCAB) and out.dtype == dtype
    # a row-subset GEMM may accumulate in a different order: allow ~1 ulp (default tolerances)
    torch.testing.assert_close(out[:, keep], full[:, keep])
    dropped = torch.ones(VOCAB, dtype=torch.bool, device=device)
    dropped[keep] = False
    assert torch.isneginf(out[:, dropped]).all()


def test_subset_logits():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for args in itertools.product(devices, (torch.float32, torch.bfloat16), (0, 1, 7),
                                  (None, 30.0), (1.0, 0.5)):
        check(*args)
    print("ok:", devices)


if __name__ == "__main__":
    test_subset_logits()
