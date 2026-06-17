import torch
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizer

__all__ = ["substitute_generate_with_print"]


def substitute_generate_with_print(model: PreTrainedModel, tokenizer: PreTrainedTokenizer):
    original_generate = model.generate

    def print_generate(input_ids: Tensor, *args, **kwargs):
        result = original_generate(input_ids, *args, **kwargs)
        print(input_ids)
        print(kwargs)
        print("inputs:", tokenizer.decode(input_ids[0, :]))
        print("-" * 10)
        print("result:", tokenizer.decode(result[0, input_ids.shape[1] :]))
        breakpoint()
        print("=" * 20)
        return result

    model.generate = print_generate
    return model
