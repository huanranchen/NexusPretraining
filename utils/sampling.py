import torch
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizer


def substitute_generate_with_power_sampling(model: PreTrainedModel, tokenizer: PreTrainedTokenizer):
    original_generate = model.generate

    def power_sampling_generate(input_ids: Tensor, *args, **kwargs):
        breakpoint()
        result = original_generate(input_ids, *args, **kwargs)
        breakpoint()
        return result
    
    model.generate = power_sampling_generate

