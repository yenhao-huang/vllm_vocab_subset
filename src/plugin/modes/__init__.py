"""One module per mode. Each defines:

- NAME: the mode name used in log and error messages.
- ENV_VAR: the variable that turns the mode on and holds the keep-list path.
- model_classes(): the vLLM classes to patch. Imports happen inside it,
  because each model module exists only in the vLLM image for that model.
"""

from . import gemma4, qwen4_mtp, qwen4_target_mtp

MODES = (qwen4_target_mtp, qwen4_mtp, gemma4)
