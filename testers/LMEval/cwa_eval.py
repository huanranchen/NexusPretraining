import torch
import glob
import os
from transformers import PreTrainedTokenizer, PreTrainedModel
from testers import (
    compute_likelihood_and_perplexity,  # C4
    lm_eval_gsm8k,
    lm_eval_humaneval,
    lm_eval_mmlu,
    lm_eval_mmlu_pro,
    lm_eval_gpqa,
    lm_eval_bbh,
    lm_eval_math,
    lm_eval_hellaswag,
    lm_eval_winogrande,
    lm_eval_mbpp,
    lm_eval_arc,
    lm_eval_lambada,
    lm_eval_piqa,
    lm_eval_openbookqa,
    lm_eval_sst2,
    gradient_similarity_between_loader_and_a_bunch_of_loader,
)
from data import collate_fn_just_input_ids, get_c4_dataset_from_hf, tokenize_and_split_dataset
from datasets import load_dataset, concatenate_datasets, get_dataset_config_names
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Dict


__all__ = [
    "eval_all_cwa",
    "eval_all_cwa_for_download",
    "eval_all_cwa_both_benchmark_and_gradient_similarity",
    "cwa_downstream_grad_similarity",
    "eval_cwa_complex_benchmark_likelihood",
]


@torch.no_grad()
def eval_all_cwa(model: PreTrainedModel, tokenizer: PreTrainedTokenizer, verbose: bool = False) -> Dict[str, float]:
    result = dict()
    # 1. GPT2 knowledge bench
    dataset = get_c4_dataset_from_hf(tokenizer)
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, collate_fn=collate_fn_just_input_ids)
    c4_likelihood = compute_likelihood_and_perplexity(model, loader)[0]
    arc_e = lm_eval_arc(model, tokenizer, task="arc_easy")
    arc_c = lm_eval_arc(model, tokenizer, task="arc_challenge")
    lambada = lm_eval_lambada(model, tokenizer)[1]
    hellaswag = lm_eval_hellaswag(model, tokenizer)
    sst2 = lm_eval_sst2(model, tokenizer)
    winogrande = lm_eval_winogrande(model, tokenizer)
    piqa = lm_eval_piqa(model, tokenizer, verbose=verbose)
    openbookqa = lm_eval_openbookqa(model, tokenizer, verbose=verbose)
    result.update(
        {
            "c4_likelihood": c4_likelihood,
            "lambada": lambada,
            "hellaswag": hellaswag,
            "sst2": sst2,
            "winogrande": winogrande,
            "openbookqa": openbookqa,
            "piqa": piqa,
            "arc_easy": arc_e,
            "arc_challenge": arc_c,
        }
    )
    # 2. advanced benchmarks
    mmlu = lm_eval_mmlu(model, tokenizer, task="mmlu")
    result["mmlu"] = mmlu
    gpqa = lm_eval_gpqa(model, tokenizer, task="gpqa_main_cot_n_shot", num_fewshot=3)
    result["gpqa"] = gpqa
    gpqa_diamond = lm_eval_gpqa(model, tokenizer, task="gpqa_diamond_cot_n_shot", num_fewshot=3)
    result["gpqa_diamond"] = gpqa_diamond
    bbh = lm_eval_bbh(model, tokenizer)
    result["bbh"] = bbh
    ###  mmlu_pro = lm_eval_mmlu_pro(model, tokenizer)
    # ###result["mmlu_pro"] = mmlu_pro
    gsm8k = lm_eval_gsm8k(model, tokenizer, task="gsm8k_cot")
    result["gsm8k"] = gsm8k
    minerva_math500 = lm_eval_math(model, tokenizer, task="minerva_math500", limit=100)
    result["minerva_math500"] = minerva_math500
    humaneval = lm_eval_humaneval(model, tokenizer, num_fewshot=3, apply_chat_template=False, limit=100)
    result["humaneval"] = humaneval
    mbpp = lm_eval_mbpp(model, tokenizer, num_fewshot=3, apply_chat_template=False)
    result["mbpp"] = mbpp
    print(result)
    # 3. Benchmark loss
    gsm8k_test = load_dataset("openai/gsm8k", "main")["test"]  # Math+CoT
    gsm8k_test = gsm8k_test.map(lambda x: tokenizer(f"Q: {x['question']}\nA: {x['answer']}"))
    gsm8k_test_loader = DataLoader(gsm8k_test, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    gsm8k_loss = compute_likelihood_and_perplexity(model, gsm8k_test_loader)[0]
    result["gsm8k_loss"] = gsm8k_loss
    humaneval = load_dataset("openai/openai_humaneval")["test"]
    humaneval = humaneval.map(lambda x: tokenizer(x["prompt"] + x["canonical_solution"]))
    humaneval_test_loader = DataLoader(humaneval, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    humaneval_loss = compute_likelihood_and_perplexity(model, humaneval_test_loader)[0]
    result["humaneval_loss"] = humaneval_loss
    mbpp = load_dataset("google-research-datasets/mbpp", "full")["test"]
    mbpp = mbpp.map(lambda x: tokenizer(x["text"] + x["code"]))
    mbpp_test_loader = DataLoader(mbpp, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    mbpp_loss = compute_likelihood_and_perplexity(model, mbpp_test_loader)[0]
    result["mbpp_loss"] = mbpp_loss
    gpqa_diamond = load_dataset("Idavidrein/gpqa", "gpqa_diamond")["train"]  # Knowledge + CoT
    gpqa_diamond = gpqa_diamond.map(lambda x: tokenizer(f"Question: {x['Question']}\nAnswer: {x['Explanation']}"))
    gpqa_diamond_test_loader = DataLoader(gpqa_diamond, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    gpqa_diamond_loss = compute_likelihood_and_perplexity(model, gpqa_diamond_test_loader)[0]
    result["gpqa_diamond_loss"] = gpqa_diamond_loss
    math500 = load_dataset("HuggingFaceH4/MATH-500")["test"]  # Math+CoT
    math500 = math500.map(lambda x: tokenizer(f"Problem: {x['problem']}\nAnswer: {x['solution']}"))
    math500_test_loader = DataLoader(math500, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    math500_loss = compute_likelihood_and_perplexity(model, math500_test_loader)[0]
    result["math500_loss"] = math500_loss
    result.update(eval_cwa_complex_benchmark_likelihood(model, tokenizer))
    print(result)
    # averaged benchmark and loss
    result["average_benchmark_8"] = (
        result["mmlu"]
        + result["gpqa"]
        + result["gpqa_diamond"]
        + result["bbh"]
        + result["gsm8k"]
        + result["minerva_math500"]
        + result["humaneval"]
        + result["mbpp"]
    ) / 8
    result["average_benchmark_loss_8"] = (
        result["mmlu_loss"]
        + result["gpqa_loss"]
        + result["gpqa_diamond_loss"]
        + result["bbh_loss"]
        + result["gsm8k_loss"]
        + result["math500_loss"]
        + result["humaneval_loss"]
        + result["mbpp_loss"]
    ) / 8
    return result


def eval_all_cwa_for_download(model: PreTrainedModel, tokenizer: PreTrainedTokenizer, verbose: bool = False) -> Dict[str, float]:
    result = dict()
    arc_e = lm_eval_arc(model, tokenizer, task="arc_easy", limit=1)
    arc_c = lm_eval_arc(model, tokenizer, task="arc_challenge", limit=1)
    lambada = lm_eval_lambada(model, tokenizer, limit=1)
    hellaswag = lm_eval_hellaswag(model, tokenizer, limit=1)
    sst2 = lm_eval_sst2(model, tokenizer, limit=1)
    winogrande = lm_eval_winogrande(model, tokenizer, limit=1)
    result.update(
        {
            "lambada": lambada,
            "hellaswag": hellaswag,
            "sst2": sst2,
            "winogrande": winogrande,
            "arc_easy": arc_e,
            "arc_challenge": arc_c,
        }
    )
    piqa = lm_eval_piqa(model, tokenizer, verbose=verbose, limit=1)
    openbookqa = lm_eval_openbookqa(model, tokenizer, verbose=verbose, limit=1)
    result["piqa"] = piqa
    result["openbookqa"] = openbookqa
    dataset = get_c4_dataset_from_hf(tokenizer)
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, collate_fn=collate_fn_just_input_ids)
    result["lambada"] = result["lambada"][1]
    c4_likelihood = compute_likelihood_and_perplexity(model, loader)[0]
    result["c4_likelihood"] = c4_likelihood
    gsm8k = lm_eval_gsm8k(model, tokenizer, task="gsm8k_cot", limit=1)
    result["gsm8k"] = gsm8k
    humaneval = lm_eval_humaneval(model, tokenizer, num_fewshot=3, apply_chat_template=False, limit=1)
    result["humaneval"] = humaneval
    mmlu = lm_eval_mmlu(model, tokenizer, task="mmlu", limit=1)
    result["mmlu"] = mmlu
    gpqa = lm_eval_gpqa(model, tokenizer, task="gpqa_main_cot_n_shot", num_fewshot=3, limit=1)
    result["gpqa"] = gpqa
    bbh = lm_eval_bbh(model, tokenizer, limit=1)
    result["bbh"] = bbh
    ###  mmlu_pro = lm_eval_mmlu_pro(model, tokenizer)
    # ###result["mmlu_pro"] = mmlu_pro
    gpqa_diamond = lm_eval_gpqa(model, tokenizer, task="gpqa_diamond_cot_n_shot", num_fewshot=3, limit=1)
    result["gpqa_diamond"] = gpqa_diamond
    minerva_math500 = lm_eval_math(model, tokenizer, task="minerva_math500", limit=1)
    result["minerva_math500"] = minerva_math500
    mbpp = lm_eval_mbpp(model, tokenizer, num_fewshot=3, apply_chat_template=False, limit=1)
    result["mbpp"] = mbpp
    # GSM8K
    gsm8k_test = load_dataset("openai/gsm8k", "main")["test"]
    gsm8k_test = gsm8k_test.map(lambda x: tokenizer(f"Q: {x['question']}\nA: {x['answer']}"))
    # humaneval
    humaneval = load_dataset("openai/openai_humaneval")["test"]
    humaneval = humaneval.map(lambda x: tokenizer(x["prompt"] + x["canonical_solution"]))
    # GPQA Diamond
    gpqa_diamond = load_dataset("Idavidrein/gpqa", "gpqa_diamond")["train"]
    gpqa_diamond = gpqa_diamond.map(lambda x: tokenizer(f"Q: {x['Question']}\nA: {x['Correct Answer']}"))
    # Math500
    math500 = load_dataset("HuggingFaceH4/MATH-500")["test"]  # Math+CoT
    math500 = math500.map(lambda x: tokenizer(f"Problem: {x['problem']}\nAnswer: {x['solution']}"))
    # MBPP
    mbpp = load_dataset("google-research-datasets/mbpp", "full")["test"]
    mbpp = mbpp.map(lambda x: tokenizer(x["text"] + x["code"]))
    # Download likelihood
    gpqa = load_dataset("Idavidrein/gpqa", "gpqa_main")["train"]  # Knowledge + CoT
    mmlu = load_dataset("cais/mmlu", "all", split="test").take(2048)  # 只取2048个样本  # Question + choice
    print(result)
    return result


def cwa_downstream_grad_similarity(model, tokenizer, train_set, batch_size_for_gradient: int = 256, num_repeats: int = 10) -> Dict[str, float]:
    """
    1. 计算训练集之间的梯度cosine similarity （因为训练过程中的log bs只是32，这里512会好得多）
    2. 计算GSM8K, HumanEval, MBPP, GPQA Diamond, Math500 等下游任务的梯度cosine similarity
    batch_size_for_gradient: 建议设置为训练时的effective batch size，以反映训练时的training dynamic
    """
    # GSM8K
    gsm8k_test = load_dataset("openai/gsm8k", "main")["test"]  # Math+CoT
    gsm8k_test = gsm8k_test.map(lambda x: tokenizer(f"Q: {x['question']}\nA: {x['answer']}"))
    gsm8k_test_loader = DataLoader(gsm8k_test, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    # HumanEval
    humaneval = load_dataset("openai/openai_humaneval")["test"]
    humaneval = humaneval.map(lambda x: tokenizer(x["prompt"] + x["canonical_solution"]))
    humaneval_test_loader = DataLoader(humaneval, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    # MBPP
    mbpp = load_dataset("google-research-datasets/mbpp", "full")["test"]
    mbpp = mbpp.map(lambda x: tokenizer(x["text"] + x["code"]))
    mbpp_test_loader = DataLoader(mbpp, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    # GPQA Diamond
    gpqa_diamond = load_dataset("Idavidrein/gpqa", "gpqa_diamond")["train"]  # Knowledge + CoT
    gpqa_diamond = gpqa_diamond.map(lambda x: tokenizer(f"Question: {x['Question']}\nAnswer: {x['Explanation']}"))
    gpqa_diamond_test_loader = DataLoader(gpqa_diamond, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    # Math500
    math500 = load_dataset("HuggingFaceH4/MATH-500")["test"]  # Math+CoT
    math500 = math500.map(lambda x: tokenizer(f"Problem: {x['problem']}\nAnswer: {x['solution']}"))
    math500_test_loader = DataLoader(math500, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    # 训练集
    test_set = train_set.take(batch_size_for_gradient * num_repeats)
    train_set = train_set.skip(batch_size_for_gradient * num_repeats)
    train_loader = DataLoader(train_set, batch_size=batch_size_for_gradient, collate_fn=collate_fn_just_input_ids, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size_for_gradient, collate_fn=collate_fn_just_input_ids, num_workers=0)

    model.requires_grad_(True)
    result = gradient_similarity_between_loader_and_a_bunch_of_loader(
        model,
        train_loader,
        [gsm8k_test_loader, humaneval_test_loader, mbpp_test_loader, gpqa_diamond_test_loader, math500_test_loader, test_loader],
        batch_size=batch_size_for_gradient,
        cycle_loaders=True,
        num_repeats=num_repeats,
    )

    result = {
        "gradient_similarity/gsm8k": result[0],
        "gradient_similarity/humaneval": result[1],
        "gradient_similarity/mbpp": result[2],
        "gradient_similarity/gpqa_diamond": result[3],
        "gradient_similarity/math500": result[4],
        "gradient_similarity/train_set": result[5],
    }
    return result


@torch.no_grad()
def eval_cwa_complex_benchmark_likelihood(model: PreTrainedModel, tokenizer: PreTrainedTokenizer, verbose: bool = False) -> Dict[str, float]:
    result = dict()
    # ---------------------------------------- 1. GPQA ----------------------------------------
    gpqa = load_dataset("Idavidrein/gpqa", "gpqa_main")["train"]  # Knowledge + CoT
    gpqa = gpqa.map(lambda x: tokenizer(f"Question: {x['Question']}\nAnswer: {x['Explanation']}"))
    gpqa_test_loader = DataLoader(gpqa, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    gpqa_loss = compute_likelihood_and_perplexity(model, gpqa_test_loader, verbose=verbose)[0]
    result["gpqa_loss"] = gpqa_loss

    # ---------------------------------------- 2. BBH ----------------------------------------
    bbh_prompts = load_dataset("Joschka/big_bench_hard", name="few_shot_prompts", split="few_shot_prompts")
    bbh_prompts = {item["dataset_name"]: item["answer_only_prompt"] for item in bbh_prompts}
    bbh_names = get_dataset_config_names("Joschka/big_bench_hard")
    bbh_names.remove("few_shot_prompts")
    bbh = []  # Question + choice

    def bbh_mapper(x, name):
        cur_prompt = bbh_prompts[name]
        question = x["question"]
        if "choices" in x:
            labels, texts = x["choices"]["label"], x["choices"]["text"]
            choices = "\n".join([f"{label} {text}" for label, text in zip(labels, texts)])
            return tokenizer(f"{cur_prompt}\nQUESTION: {question}\nOPTIONS: {choices}\ANSWER: {x['target']}")
        else:
            return tokenizer(f"{cur_prompt}\nQUESTION: {question}\nANSWER: {x['target']}")

    for name in tqdm(bbh_names):
        dataset = load_dataset("Joschka/big_bench_hard", name=name, split=name).take(64)  # 只取64个，共64*27=1728个样本
        dataset = dataset.map(lambda x: bbh_mapper(x, name=name)).remove_columns(dataset.column_names)
        bbh.append(dataset)

    bbh = concatenate_datasets(bbh)
    bbh_test_loader = DataLoader(bbh, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    bbh_loss = compute_likelihood_and_perplexity(model, bbh_test_loader, verbose=verbose)[0]
    result["bbh_loss"] = bbh_loss

    # ---------------------------------------- 3. MMLU ----------------------------------------
    mmlu = load_dataset("cais/mmlu", "all", split="test").take(2048)  # 只取2048个样本  # Question + choice

    def mmlu_mapper(x):
        question = x["question"]
        choices = "    ,".join([f"{i}: {c}" for i, c in enumerate(x["choices"])])
        return tokenizer(f"Question: {question}\nChoices: {choices}\nAnswer: {x['answer']}")

    mmlu = mmlu.map(mmlu_mapper)
    mmlu_test_loader = DataLoader(mmlu, batch_size=1, collate_fn=collate_fn_just_input_ids, num_workers=0)
    mmlu_loss = compute_likelihood_and_perplexity(model, mmlu_test_loader, verbose=verbose)[0]
    result["mmlu_loss"] = mmlu_loss
    return result




def eval_all_cwa_both_benchmark_and_gradient_similarity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    train_set,
    batch_size_for_gradient: int = 256,
    num_repeats: int = 10,
    verbose: bool = False,
):
    benchmark_result = eval_all_cwa(model, tokenizer, verbose=verbose)
    gradient_similarity_result = cwa_downstream_grad_similarity(
        model, tokenizer, train_set, batch_size_for_gradient=batch_size_for_gradient, num_repeats=num_repeats
    )
    # pretraining loss
    test_set = train_set.take(8192)
    test_loader = DataLoader(test_set, batch_size=4, collate_fn=collate_fn_just_input_ids, num_workers=0)
    pretrain_loss = compute_likelihood_and_perplexity(model, test_loader, verbose=verbose)[0]
    result = {**benchmark_result, **gradient_similarity_result, "pretrain_loss": pretrain_loss}
    return result
