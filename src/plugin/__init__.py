"""vLLM general plugin: restrict the Gemma4 or Qwen4 lm_head to a fixed token subset.

Each variable points to a model-specific .npy array of token IDs:
- LMHEAD_VOCAB_SUBSET_PATH: Gemma4ForCausalLM.
- QWEN4_SUBSET_PATH: the Qwen4 main model (Qwen4ExpForCausalLM) and its MTP
  draft (Qwen4ExpMTP). Output is limited to the subset.
- QWEN4_MTP_SUBSET_PATH: only the MTP draft. The main model still verifies
  against the full vocabulary, so output is not limited. When both Qwen4
  variables are set, the MTP draft uses this one.
When no variable is set the plugin does nothing, so one image can run both
the baseline and the subset version.

Requires tensor_parallel_size=1, and an unquantized lm_head.

Flow:
1. On startup vLLM calls register(), which replaces
   the selected model's compute_logits with compute_logits_subset.
2. The first time the model computes logits, the kept rows of lm_head are
   copied into a small matrix.
3. Every later step computes logits with the small matrix only; tokens not
   in the keep list get -inf.
"""

import logging
import os

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger("vocab_trim")

ENV_VAR = "LMHEAD_VOCAB_SUBSET_PATH"
QWEN4_ENV_VAR = "QWEN4_SUBSET_PATH"
QWEN4_MTP_ENV_VAR = "QWEN4_MTP_SUBSET_PATH"


# ---------------------------------------------------------------------------
# 1. Plugin entry point
# ---------------------------------------------------------------------------

def register() -> None:
    """Called automatically by vLLM on startup (entry point declared in pyproject.toml).

    Note: vLLM calls this once in every process, and possibly several times in
    the same process, so it must be safe to run repeatedly.
    """
    for model_cls, path in select_targets():
        if hasattr(model_cls, "vocab_subset_keep_ids"):
            continue
        keep_ids = np.unique(np.load(path).astype(np.int64))
        if not keep_ids.size or keep_ids[0] < 0:
            raise ValueError("Expected a nonempty list of nonnegative token IDs")
        model_cls.vocab_subset_keep_ids = keep_ids
        model_cls.compute_logits = compute_logits_subset
        logger.warning("vocab subset plugin patched %s (%d ids from %s)",
                       model_cls.__name__, keep_ids.size, path)


def select_targets() -> list[tuple[type, str]]:
    """Return (model class, keep-list path) pairs from the environment variables.

    Model modules are imported only when selected: each one exists only in the
    vLLM image for that model.
    """
    qwen4_path = os.environ.get(QWEN4_ENV_VAR)
    mtp_path = os.environ.get(QWEN4_MTP_ENV_VAR) or qwen4_path
    targets = []
    if qwen4_path:
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForCausalLM
        targets.append((Qwen4ExpForCausalLM, qwen4_path))
    if mtp_path:
        from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP
        targets.append((Qwen4ExpMTP, mtp_path))
    if not targets and os.environ.get(ENV_VAR):
        from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM
        targets.append((Gemma4ForCausalLM, os.environ[ENV_VAR]))
    return targets


# ---------------------------------------------------------------------------
# 2. Replacement compute_logits
# ---------------------------------------------------------------------------

def compute_logits_subset(
    self, hidden_states: torch.Tensor, spec_step_idx: int = 0
) -> torch.Tensor:
    """Qwen4 uses the same head for every speculative step."""
    # The model does not exist yet when register() runs, so the small matrix is
    # built on the first call. That call happens during vLLM's startup
    # profiling run, after the weights have been loaded.
    if not hasattr(self, "vocab_subset_weight"):
        keep_idx, weight = build_subset_weight(self, hidden_states.dtype)
        self.vocab_subset_idx = keep_idx
        self.vocab_subset_weight = weight

    lp = self.logits_processor
    return subset_logits(
        hidden_states,
        weight_sub=self.vocab_subset_weight,
        keep_idx=self.vocab_subset_idx,
        vocab_size=lp.org_vocab_size,
        soft_cap=lp.soft_cap,
        scale=lp.scale,
    )


# ---------------------------------------------------------------------------
# 3. Build the small matrix
# ---------------------------------------------------------------------------

# Small matrices already built, keyed by (lm_head weight address, keep list).
# The Qwen4 MTP draft can share the main model's lm_head; with the same keep
# list both models then reuse one copy instead of allocating two.
_SUBSET_CACHE: dict[tuple[int, bytes], tuple[torch.Tensor, torch.Tensor]] = {}


def build_subset_weight(model, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy the kept rows of lm_head. Returns (kept token ids, small matrix)."""
    keep_ids = model.vocab_subset_keep_ids
    check_supported(model, dtype, keep_ids)

    lm_head = model.lm_head
    vocab_size = model.logits_processor.org_vocab_size
    key = (lm_head.weight.data_ptr(), keep_ids.tobytes())
    if key in _SUBSET_CACHE:
        logger.warning("vocab subset active: lm_head %d -> %d rows (%.1f%%) in %s, "
                       "sharing the copy of an identical lm_head",
                       vocab_size, keep_ids.size, 100 * keep_ids.size / vocab_size,
                       type(model).__name__)
        return _SUBSET_CACHE[key]

    keep_idx = torch.as_tensor(keep_ids, device=lm_head.weight.device)

    # Make a new, separate matrix. The original lm_head must stay intact because
    # it shares its weight with the input embedding (tie_word_embeddings).
    weight = lm_head.weight.index_select(0, keep_idx).contiguous()

    logger.warning("vocab subset active: lm_head %d -> %d rows (%.1f%%) in %s",
                   vocab_size, keep_ids.size, 100 * keep_ids.size / vocab_size,
                   type(model).__name__)
    _SUBSET_CACHE[key] = (keep_idx, weight)
    return keep_idx, weight


def check_supported(model, dtype: torch.dtype, keep_ids: np.ndarray) -> None:
    """Fail fast on unsupported settings instead of silently computing wrong logits."""
    lm_head = model.lm_head
    lp = model.logits_processor
    problems = []

    if lm_head.tp_size != 1:
        # With TP > 1, lm_head is split by vocabulary across GPUs, so keep ids would not line up
        problems.append("tensor_parallel_size must be 1")

    if lp.logits_as_input:
        # In this mode the input is already logits; there is no lm_head multiply
        problems.append("logits_as_input is unsupported")

    if lp.head_dtype not in (None, dtype):
        # vLLM would cast to another dtype before the multiply; not implemented here
        problems.append("custom head_dtype is unsupported")

    if not type(lm_head.quant_method).__name__.startswith("Unquantized"):
        # Quantized weights are not a plain matrix, so rows cannot be selected directly
        problems.append("lm_head must be unquantized")

    if keep_ids[-1] >= lp.org_vocab_size:
        # keep_ids is sorted, so the last element is the largest
        problems.append("keep ids exceed the vocabulary")

    if problems:
        raise RuntimeError("vocab subset: " + "; ".join(problems))


# ---------------------------------------------------------------------------
# 4. Core math (no vLLM dependency, so it can be unit-tested on its own)
# ---------------------------------------------------------------------------

def subset_logits(
    hidden_states: torch.Tensor,
    weight_sub: torch.Tensor,
    keep_idx: torch.Tensor,
    vocab_size: int,
    soft_cap: float | None = None,
    scale: float = 1.0,
) -> torch.Tensor:
    """Compute logits for kept tokens only, then scatter them into a full-vocab tensor (-inf elsewhere).

    Same steps as vLLM's LogitsProcessor: projection -> soft-cap -> scale.
    The output still covers the full vocabulary, so the sampler, penalties,
    logprobs, etc. need no changes.

    hidden_states: [num_tokens, hidden]
    weight_sub:    [num_keep, hidden], the kept rows of lm_head
    keep_idx:      [num_keep], the token id of each row
    returns:       [num_tokens, vocab_size]
    """
    # Projection: multiply by the kept rows only -> [num_tokens, num_keep]
    logits = F.linear(hidden_states, weight_sub)

    # Soft-cap: Gemma's final_logit_softcapping squashes logits into (-cap, cap)
    if soft_cap is not None:
        logits = torch.tanh(logits / soft_cap) * soft_cap

    if scale != 1.0:
        logits = logits * scale

    # Back to full vocab size: fill with -inf, then write kept logits at their token ids
    num_tokens = logits.shape[0]
    full_logits = logits.new_full((num_tokens, vocab_size), float("-inf"))
    full_logits.index_copy_(1, keep_idx, logits)
    return full_logits
