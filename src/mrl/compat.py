"""Work-arounds for library versions in this environment."""


def allow_explicit_head_dim() -> None:
    """Transformers 5 rejects a Llama config whose hidden size is not a multiple of the head count,
    even when head_dim is set and the model code uses it (Kanana-1.5-2.1B: hidden size 1792,
    24 heads of 128). Skip that check when head_dim is given; keep it otherwise."""
    from transformers import LlamaConfig

    validators = LlamaConfig.__class_validators__
    for i, check in enumerate(validators):
        if check.__name__ == "validate_architecture" and not getattr(check, "_relaxed", False):

            def relaxed(self, check=check):
                if self.head_dim in (None, self.hidden_size // self.num_attention_heads):
                    check(self)

            relaxed.__name__ = "validate_architecture"
            relaxed._relaxed = True
            validators[i] = relaxed


def avoid_math_sdpa_for_gqa() -> bool:
    """PyTorch wheels for Windows ship without flash attention, and the memory-efficient kernel
    does not take enable_gqa. Transformers passes enable_gqa whenever there is no mask, so grouped
    query attention falls back to the math kernel, which stores the full L x L score matrix
    (1.6 GB for one layer's forward and backward at 2,048 tokens). Repeating the key and value
    heads first keeps the memory-efficient kernel. No change where flash attention is available.
    Returns whether the work-around is in effect."""
    import torch

    if not torch.cuda.is_available() or torch.backends.cuda.is_flash_attention_available():
        return False
    from transformers.integrations import sdpa_attention

    if getattr(sdpa_attention.use_gqa_in_sdpa, "_relaxed", False):
        return True
    original = sdpa_attention.use_gqa_in_sdpa

    def use_gqa(attention_mask, key, value):
        return False if attention_mask is None else original(attention_mask, key, value)

    use_gqa._relaxed = True
    sdpa_attention.use_gqa_in_sdpa = use_gqa
    return True
