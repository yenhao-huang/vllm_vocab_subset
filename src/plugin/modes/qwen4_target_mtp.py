"""Mode qwen4_target_mtp: trim the Qwen4 target model and its MTP draft.

Output is limited to the subset. The draft is trimmed too, because any draft
token outside the subset would always be rejected by the trimmed target.
"""

NAME = "qwen4_target_mtp"
ENV_VAR = "QWEN4_SUBSET_PATH"


def model_classes() -> list[type]:
    # The target's logits come from Qwen4ExpForConditionalGeneration.compute_logits,
    # which calls language_model.compute_logits on a Qwen4ExpForCausalLM.
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForCausalLM
    from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP

    return [Qwen4ExpForCausalLM, Qwen4ExpMTP]
