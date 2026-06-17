import torch
import json
from transformers import PreTrainedModel, PreTrainedTokenizer
from lm_eval import evaluator, tasks
from lm_eval.models.huggingface import HFLM
from typing import Tuple, Dict, Iterable


__all__ = [
    "lm_eval_lambada",
    "lm_eval_hellaswag",
    "lm_eval_sst2",
    "lm_eval_winogrande",
    "lm_eval_arc",
    "lm_eval_all_current_gpt2_level_bench",
]


def lm_eval_lambada(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "lambada_openai",
    limit: int = 10000,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    **kwargs,
):
    """
    Tasks designed to predict the endings of text passages, testing language prediction skills.
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/lambada/README.md
    Usually predict the last word.
    """
    assert task in ["lambada_openai", "lambada_standard"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=1,
    )
    perplexity, acc = results["results"][task]["perplexity,none"], results["results"][task]["acc,none"]
    print("LAMBADA perplexity: ", perplexity, " acc: ", acc)
    print("-" * 10)
    return perplexity, acc


def lm_eval_hellaswag(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "hellaswag",
    limit: int = 1000,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    num_fewshot: int = 5,
    save_sample_path: str = None,
):
    """
    Tasks to predict the ending of stories or scenarios, testing comprehension and creativity.
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hellaswag/README.md
    Multichoic, choose the best continuation.
    """
    assert task in ["hellaswag"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=1,
        num_fewshot=num_fewshot,
    )
    if save_sample_path is not None:
        json.dump(results["samples"][task], open(save_sample_path, "w"), indent=4)
    acc = results["results"][task]["acc_norm,none"]
    print("HELLASWAG acc: ", acc)
    print("-" * 10)
    return acc


def lm_eval_sst2(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "sst2",
    limit: int = 10000,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    **kwargs,
):
    """
    情感分类
    GPT-2
    few_shot v.s. acc
    0 51.4
    1 56.7
    2 55.6
    3 56.7
    5 55.8
    10 55.1
    100 58.3 (居然没因为out of context length炸,感觉代码还是有问题
    """
    assert task in ["sst2"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=1,
        num_fewshot=1,
    )
    acc = results["results"][task]["acc,none"]
    print("SST2 acc: ", acc)
    print("-" * 10)
    return acc


def lm_eval_winogrande(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "winogrande",
    limit: int = 10000,  # total 2534
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    num_fewshot: int = None,
):
    """
    https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/winogrande
    Usually predict the last word.
    """
    assert task in ["winogrande"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=10,
        num_fewshot=num_fewshot,
    )
    result = results["results"][task]["acc,none"]
    print("WinoGrande Acc: ", result)
    print("-" * 10)
    return result


def lm_eval_arc(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: str = "arc_easy",
    limit: int = 1000,  # total: arc-easy 9501, arc-challenge 4687
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    num_fewshot: int = 10,
    verbose: bool = False,
    **kwargs,
):
    """
    https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/arc/README.md
    four-way MCQ questions involving grade 3-9 basic science
    kaiyue (in his OLMo) uses 10-shot, see
    https://github.com/WhenWen/marin/blob/c612efaf63d7fe2db17f5d117a921ac10722c5cd/experiments/evals/task_configs.py#L13
    """
    assert task in ["arc_easy", "arc_challenge"]
    hf_model = HFLM(pretrained=model, tokenizer=tokenizer, device=device)
    results = evaluator.simple_evaluate(
        model=hf_model,
        tasks=[task],
        limit=limit,
        batch_size=10,
        num_fewshot=num_fewshot,
    )
    result = results["results"][task]["acc,none"]
    print(f"{task} Acc: ", result)
    print("-" * 10)
    return result


def lm_eval_all_current_gpt2_level_bench(model: PreTrainedModel, tokenizer: PreTrainedTokenizer, verbose: bool = False):
    arc_e = lm_eval_arc(model, tokenizer, task="arc_easy")
    arc_c = lm_eval_arc(model, tokenizer, task="arc_challenge")
    lambada = lm_eval_lambada(model, tokenizer)
    hellaswag = lm_eval_hellaswag(model, tokenizer)
    sst2 = lm_eval_sst2(model, tokenizer)
    winogrande = lm_eval_winogrande(model, tokenizer)
    results = {
        "lambada": lambada,
        "hellaswag": hellaswag,
        "sst2": sst2,
        "winogrande": winogrande,
        "arc_easy": arc_e,
        "arc_challenge": arc_c,
    }
    if verbose:
        print(results)
    return results
