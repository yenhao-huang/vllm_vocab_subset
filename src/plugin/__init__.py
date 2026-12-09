"""vLLM general plugin: restrict lm_head to a fixed token subset.

Set one variable to a model-specific .npy array of token IDs to choose a mode:

| Mode             | Variable                 | Trimmed heads              |
|------------------|--------------------------|----------------------------|
| qwen4_target_mtp | QWEN4_SUBSET_PATH        | Qwen4 target and MTP draft |
| qwen4_mtp        | QWEN4_MTP_SUBSET_PATH    | Qwen4 MTP draft only       |
| gemma4           | LMHEAD_VOCAB_SUBSET_PATH | Gemma4                     |

When no variable is set the plugin does nothing, so one image can run both
the baseline and the subset version. Setting more than one is an error.

Layout: modes/ says which classes each mode patches; core.py does the patching
and the logits math.
"""

import os

from .core import patch_model_class
from .modes import MODES


def register() -> None:
    """Called automatically by vLLM on startup (entry point declared in pyproject.toml).

    Note: vLLM calls this once in every process, and possibly several times in
    the same process, so it must be safe to run repeatedly.
    """
    mode = select_mode()
    if mode is None:
        return
    path = os.environ[mode.ENV_VAR]
    for model_cls in mode.model_classes():
        patch_model_class(model_cls, path)


def select_mode():
    """Return the mode module whose variable is set, or None. An empty value counts as unset."""
    active = [mode for mode in MODES if os.environ.get(mode.ENV_VAR)]
    if len(active) > 1:
        raise RuntimeError("vocab subset: set only one of "
                           + ", ".join(mode.ENV_VAR for mode in active))
    return active[0] if active else None
