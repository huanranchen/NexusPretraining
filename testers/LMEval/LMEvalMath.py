import torch
import os
import json
from transformers import PreTrainedModel, PreTrainedTokenizer
from lm_eval import evaluator, tasks
from lm_eval.models.huggingface import HFLM
from typing import Tuple, Dict, Iterable


__all__ = ["lm_eval_gsm8k", "lm_eval_math", "lm_eval_aime"]


def lm_eval_gsm8k(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "gsm8k_cot_llama",
    limit: int = 100,
    device="cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    num_fewshot: int = None,
    save_sample_path: str = None,
    **kwargs
) -> float:
    """
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gsm8k/README.md
    """
    assert task in ["gsm8k", "gsm8k_cot", "gsm8k_cot_self_consistency", "gsm8k_cot_llama"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=1,
        num_fewshot=num_fewshot,
        # apply_chat_template=True,
        log_samples=True,
        gen_kwargs=kwargs,
    )
    if save_sample_path is not None:
        json.dump(results["samples"], open(save_sample_path, "w"), indent=4)
    score = results["results"][task]["exact_match,flexible-extract"].item()
    print("GSM8k Score: ", score)
    print("-" * 10)
    return score


def lm_eval_math_robustness(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "score_prompt_robustness_math",
    limit: int = 10,
    device="cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    system_instruction: str = None,
    num_fewshot: int = None,
    **kwargs
) -> float:
    """
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/score/README.md
    """
    assert task in ["score_prompt_robustness_math", "score_non_greedy_robustness_math"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=10,
        num_fewshot=num_fewshot,
        # apply_chat_template=True,
        log_samples=True,
        gen_kwargs=kwargs,
        system_instruction=system_instruction,
    )
    # 使用第8个prompt（因为是从0开始）：'7_accuracy,none': 0.5714285714285714
    print(results["results"][task])
    score = results["results"][task]["7_accuracy,none"].item()
    print("MATH Score: ", results["results"][task])
    print("-" * 10)
    return score


def lm_eval_math(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "minerva_math",
    limit: int = 10,
    device="cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    system_instruction: str = None,
    num_fewshot: int = None,  # minerva默认4shot，最好别修改
    save_sample_path: str = None,
    **kwargs
) -> float:
    """
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/score/README.md
    """
    assert task in [
        "hendrycks_math",
        "hendrycks_math_algebra",
        "hendrycks_math_counting_and_prob",
        "hendrycks_math_geometry",
        "hendrycks_math_intermediate_algebra",
        "hendrycks_math_num_theory",
        "hendrycks_math_prealgebra",
        "hendrycks_math_precalc",
        "hendrycks_math500",
        "minerva_math",
        "minerva_math_algebra",
        "minerva_math_counting_and_prob",
        "minerva_math_geometry",
        "minerva_math_intermediate_algebra",
        "minerva_math_num_theory",
        "minerva_math_prealgebra",
        "minerva_math_precalc",
        "minerva_math500",
    ]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=10,
        num_fewshot=num_fewshot,
        # apply_chat_template=True,
        log_samples=True,
        gen_kwargs=kwargs,
        system_instruction=system_instruction,
    )
    if save_sample_path is not None:
        json.dump(results["samples"], open(save_sample_path, "w"), indent=4)
    score = results["results"][task]["math_verify,none"]
    print("MATH Score: ", results["results"][task])
    print("-" * 10)
    return score


def lm_eval_aime(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "aime25",
    limit: int = 10,
    device="cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    system_instruction: str = None,
    num_fewshot: int = None,
    **kwargs
) -> float:
    """
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/score/README.md
    """
    assert task in ["aime", "aime24", "aime25"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=10,
        num_fewshot=num_fewshot,
        apply_chat_template=True,
        log_samples=True,
        gen_kwargs=kwargs,
        system_instruction=system_instruction,
    )
    score = results["results"][task]
    print("AIME Score: ", score)
    print("-" * 10)
    return score["exact_match,none"]
