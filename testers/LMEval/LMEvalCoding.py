import torch
import os
import json
from transformers import PreTrainedModel, PreTrainedTokenizer
from lm_eval import evaluator, tasks
from lm_eval.models.huggingface import HFLM
from typing import Tuple, Dict, Iterable


__all__ = ["lm_eval_humaneval", "lm_eval_mbpp"]


def lm_eval_humaneval(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "humaneval_instruct",
    limit: int = 100,
    device: str = "cuda",
    verbose: bool = False,
    system_instruction: str = None,
    num_fewshot: int = None,
    apply_chat_template: bool = True,
    save_sample_path: str = None,
    **kwargs
) -> float:
    """
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/humaneval/README.md
    """
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"  # warning: Please read the warning!!!
    assert task in ["humaneval", "humaneval_64", "humaneval_instruct", "humaneval_instruct_64"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=1,
        apply_chat_template=apply_chat_template,
        confirm_run_unsafe_code=True,  # warning: Please read the warning!!!
        system_instruction=system_instruction,
        gen_kwargs=kwargs,
        num_fewshot=num_fewshot,
        log_samples=True,
    )
    if save_sample_path is not None:
        json.dump(results["samples"], open(save_sample_path, "w"), indent=4)
    score = results["results"][task]["pass@1,create_test"].item()
    print("Humaneval Score: ", score)
    print("-" * 10)
    return score


def lm_eval_mbpp(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "mbpp",
    limit: int = 100,
    device: str = "cuda",
    verbose: bool = False,
    system_instruction: str = None,
    num_fewshot: int = None,
    apply_chat_template: bool = True,
    **kwargs
) -> float:
    """
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/humaneval/README.md
    """
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"  # warning: Please read the warning!!!
    assert task in ["mbpp"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=1,
        apply_chat_template=apply_chat_template,
        confirm_run_unsafe_code=True,  # warning: Please read the warning!!!
        system_instruction=system_instruction,
        gen_kwargs=kwargs,
        num_fewshot=num_fewshot,
    )
    score = results["results"][task]["pass_at_1,none"]
    print("MBPP Score: ", score)
    print("-" * 10)
    return score


# TODO: AGIEval
