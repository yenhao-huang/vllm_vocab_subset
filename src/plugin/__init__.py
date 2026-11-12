"""vLLM general plugin: make Gemma4's lm_head compute logits only for a fixed token subset.

Usage: set LMHEAD_VOCAB_SUBSET_PATH=<keep-list .npy>, then run vllm serve.
When the variable is unset the plugin does nothing, so one image can run both
the baseline and the subset version.

Supports only vLLM v0.32.0, tensor_parallel_size=1, and an unquantized lm_head.

Flow:
1. On startup vLLM calls register(), which replaces
   Gemma4ForCausalLM.compute_logits with compute_logits_subset.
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

logger = logging.getLogger("vllm_vocab_subset")

ENV_VAR = "LMHEAD_VOCAB_SUBSET_PATH"


# ---------------------------------------------------------------------------
# 1. Plugin entry point
# ---------------------------------------------------------------------------

def register() -> None:
    """Called automatically by vLLM on startup (entry point declared in pyproject.toml).

    Note: vLLM calls this once in every process, and possibly several times in
    the same process, so it must be safe to run repeatedly.
    """
    path = os.environ.get(ENV_VAR)
    if not path:
        return  # Variable not set: plugin disabled

    # Imported here so the vLLM model code is not loaded when the plugin is disabled
    from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM

    if hasattr(Gemma4ForCausalLM, "vocab_subset_keep_ids"):
        return  # Already patched; do not patch again

    # Sort and deduplicate (index_copy_ must not receive duplicate indices)
    keep_ids = np.unique(np.load(path).astype(np.int64))

    # Store the keep list on the class and replace compute_logits
    Gemma4ForCausalLM.vocab_subset_keep_ids = keep_ids
    Gemma4ForCausalLM.compute_logits = compute_logits_subset

    logger.warning("vocab subset plugin patched Gemma4ForCausalLM (%d ids from %s)",
                   keep_ids.size, path)


# ---------------------------------------------------------------------------
# 2. Replacement compute_logits
# ---------------------------------------------------------------------------

def compute_logits_subset(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Replaces Gemma4ForCausalLM.compute_logits. `self` is the model."""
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

def build_subset_weight(model, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy the kept rows of lm_head. Returns (kept token ids, small matrix)."""
    keep_ids = model.vocab_subset_keep_ids
    check_supported(model, dtype, keep_ids)

    lm_head = model.lm_head
    keep_idx = torch.as_tensor(keep_ids, device=lm_head.weight.device)

    # Make a new, separate matrix. The original lm_head must stay intact because
    # it shares its weight with the input embedding (tie_word_embeddings).
    weight = lm_head.weight.index_select(0, keep_idx).contiguous()

    vocab_size = model.logits_processor.org_vocab_size
    logger.warning("vocab subset active: lm_head %d -> %d rows (%.1f%%)",
                   vocab_size, keep_ids.size, 100 * keep_ids.size / vocab_size)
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
