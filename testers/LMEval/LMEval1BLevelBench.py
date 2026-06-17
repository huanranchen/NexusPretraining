import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from lm_eval import evaluator, tasks
from lm_eval.models.huggingface import HFLM
from typing import Tuple, Dict, Iterable
from .LMEvalGPTLevelBench import lm_eval_all_current_gpt2_level_bench


__all__ = ["lm_eval_all_current_1b_level_bench", "lm_eval_openbookqa", "lm_eval_piqa"]


def lm_eval_openbookqa(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "openbookqa",
    limit: int = 10000,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    **kwargs,
):
    """
    4-way multiple choice question answering task that requires multi-step reasoning
    https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/openbookqa
    """
    assert task in ["openbookqa"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=1,
    )
    acc = results["results"][task]["acc_norm,none"]
    print("OPENBOOKQA acc: ", acc)
    print("-" * 10)
    return acc


def lm_eval_piqa(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "piqa",
    limit: int = 10000,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    num_fewshot: int = 10,
    verbose: bool = False,
    **kwargs,
):
    """
    answer questions based on a passage
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/piqa/README.md
    """
    assert task in ["piqa"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=1,
        num_fewshot=num_fewshot,
    )
    acc = results["results"][task]["acc_norm,none"]
    print("PIQA acc: ", acc)
    print("-" * 10)
    return acc


def lm_eval_wsc273(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "wsc273",
    limit: int = 10000,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    **kwargs,
):
    """
    answer questions based on a passage
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/wsc273/README.md
    """
    assert task in ["wsc273"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=1,
    )
    acc = results["results"][task]["acc_norm,none"]
    print("WSC273 acc: ", acc)
    print("-" * 10)
    return acc


def lm_eval_all_current_1b_level_bench(model: PreTrainedModel, tokenizer: PreTrainedTokenizer, verbose: bool = False):
    # wsc273 = lm_eval_wsc273(model, tokenizer, verbose=verbose)
    piqa = lm_eval_piqa(model, tokenizer, verbose=verbose)
    openbookqa = lm_eval_openbookqa(model, tokenizer, verbose=verbose)
    results = lm_eval_all_current_gpt2_level_bench(model, tokenizer)
    results["piqa"] = piqa
    results["openbookqa"] = openbookqa
    # results["wsc273"] = wsc273
    if verbose:
        print(results)
    return results
