"""Mode gemma4: trim the Gemma4 lm_head. Output is limited to the subset."""

NAME = "gemma4"
ENV_VAR = "LMHEAD_VOCAB_SUBSET_PATH"


def model_classes() -> list[type]:
    from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM

    return [Gemma4ForCausalLM]
