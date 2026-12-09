"""Mode qwen4_mtp: trim only the Qwen4 MTP draft.

The target model still verifies drafts against the full vocabulary, so output
is not limited to the subset.
"""

NAME = "qwen4_mtp"
ENV_VAR = "QWEN4_MTP_SUBSET_PATH"


def model_classes() -> list[type]:
    from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP

    return [Qwen4ExpMTP]
