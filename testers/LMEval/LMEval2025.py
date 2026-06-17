import torch
import os
from transformers import PreTrainedModel, PreTrainedTokenizer
from lm_eval import evaluator, tasks
from lm_eval.models.huggingface import HFLM
from typing import Tuple, Dict, Iterable


__all__ = [
    "lm_eval_mmlu",
    "lm_eval_truthfulqa",
    "lm_eval_mmlu_pro",
    "lm_eval_gpqa",
    "lm_eval_bbh",
]


def lm_eval_mmlu(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "mmlu_generative",
    limit: int = 10,
    device="cuda" if torch.cuda.is_available() else "cpu",
    num_fewshot: int = 5,
    system_instruction: str = None,
    verbose: bool = False,
    **kwargs
) -> float:
    """
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/mmlu/README.md
    """
    assert task in ["mmlu", "mmlu_continuation", "mmlu_generation", "mmlu_generative"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=10,
        gen_kwargs=dict(do_sample=False),
        system_instruction=system_instruction,
        num_fewshot=num_fewshot,
        **kwargs
    )
    results = results["results"]
    if "gen" in task:
        score = sum(result["exact_match,get_response"] for task_name, result in results.items() if "exact_match,get_response" in result)
    else:
        score = sum(result["acc,none"] for task_name, result in results.items())
    score /= len(results)
    print("MMLU Score: ", score)
    print("-" * 10)
    return score


def lm_eval_mmlu_pro(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "score_prompt_robustness_mmlu_pro",
    limit: int = 128,
    device="cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    system_instruction: str = None,
    **kwargs
) -> float:
    """
    https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/score
    """
    assert task in ["score_prompt_robustness_mmlu_pro"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=10,
        # apply_chat_template=True,
        gen_kwargs=dict(do_sample=False),
        system_instruction=system_instruction,
    )
    results = results["results"]
    score = results[task]["9_macro_accuracy,none"]
    print("MMLU Pro Score: ", score)
    print("-" * 10)
    return score


def lm_eval_gpqa(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "gpqa_main_cot_n_shot",
    limit: int = 128,
    num_fewshot: int = 3,
    device="cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    system_instruction: str = None,
    **kwargs
) -> float:
    """
    https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/gpqa
    """
    all_tasks = [
        "gpqa_{}_zeroshot",
        "gpqa_{}_n_shot",
        "gpqa_{}_generative_n_shot",  # Generative one
        "gpqa_{}_cot_zeroshot",
        "gpqa_{}_cot_n_shot",
    ]
    all_tasks = [t.format(d) for t in all_tasks for d in ["main", "diamond", "extended"]]
    assert task in all_tasks
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=1,
        # apply_chat_template=True,
        # gen_kwargs=dict(do_sample=False),
        system_instruction=system_instruction,
        num_fewshot=num_fewshot,  # follow chengyin的scaling law evaluation
    )
    results = results["results"]
    score = results[task]["exact_match,flexible-extract"]
    print("GPQA Score: ", score)
    print("-" * 10)
    return score


def lm_eval_bbh(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "bbh_cot_fewshot",
    limit: int = 10,
    device="cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    system_instruction: str = None,
    num_fewshot: int = 3,
) -> float:
    """
    bbh is the same as bbh_cot_fewshot.
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/bbh/README.md
    """
    assert task in ["bbh", "bbh_zeroshot", "bbh_fewshot", "bbh_cot_fewshot", "bbh_cot_zeroshot"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=10,
        # apply_chat_template=True,
        gen_kwargs=dict(do_sample=False),
        system_instruction=system_instruction,
        num_fewshot=num_fewshot,
    )
    results = results["results"]
    scores = [i["exact_match,get-answer"] for i in results.values()]
    score = sum(scores) / len(scores)
    print("BBH Score: ", score)
    print("-" * 10)
    return score


def lm_eval_truthfulqa(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "truthfulqa_gen",
    limit: int = 100,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    **kwargs
) -> float:
    """
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gsm8k/README.md
    """
    assert task in ["truthfulqa_mc1", "truthfulqa_mc2", "truthfulqa_gen"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        max_batch_size=128,
        apply_chat_template=True,
        gen_kwargs=kwargs,
    )
    score = results["results"][task]["bleu_acc,none"] if "gen" in task else results["results"][task]["acc,none"]
    print("TruthfulQA Score: ", score)
    print("-" * 10)
    return score
