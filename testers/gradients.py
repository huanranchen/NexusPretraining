import torch
from transformers import PreTrainedModel, AutoModelForCausalLM
from transformers.utils.logging import disable_progress_bar, enable_progress_bar
from torch.utils.data import DataLoader
from torch import Tensor
from tqdm import tqdm
from itertools import cycle
from accelerate import Accelerator
from typing import List, Dict
from utils.distance import large_model_similarity_gram, large_model_similarity

__all__ = [
    "get_grad",
    "get_grad_ddp",
    "get_gradient_signal_to_noise_ratio",
    "gradient_similarity_of_two_loaders_with_different_batch_size",
    "gradient_similarity_between_loader_and_a_bunch_of_loader",
]


@torch.enable_grad()
def get_grad(model: PreTrainedModel, loader: DataLoader, verbose: bool = False) -> Dict[str, Tensor]:
    """
    注: 求的是average gradient
    """
    criterion = torch.nn.CrossEntropyLoss()
    pbar = tqdm(loader) if verbose else loader
    num_batch = 0
    for input_ids in pbar:
        if isinstance(input_ids, dict):
            input_ids = {k: v.to(model.device) for k, v in input_ids.items()}
            labels = input_ids.pop("labels")
            logits = model(**input_ids, return_logits=True).logits
            loss = criterion(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        else:
            input_ids = input_ids.to(model.device)
            loss = model(input_ids, labels=input_ids).loss
        loss.backward()
        num_batch += 1
    grads = {name: (param.grad / num_batch).cpu() for name, param in model.named_parameters() if param.grad is not None}
    model.zero_grad()
    return grads


@torch.enable_grad()
def get_grad_ddp(
    model: PreTrainedModel, loader: DataLoader, accelerator: Accelerator, prepare: bool = True, verbose: bool = False
) -> Dict[str, Tensor]:
    """
    注: 求的是average gradient
    返回的梯度在accelerator.device上
    """
    criterion = torch.nn.CrossEntropyLoss()
    if prepare:
        model, loader = accelerator.prepare(model, loader)
    num_batch = 0
    pbar = tqdm(loader) if verbose else loader
    with accelerator.no_sync(model):
        for input_ids in pbar:
            if isinstance(input_ids, dict):
                input_ids = {k: v.to(accelerator.device) for k, v in input_ids.items()}
                labels = input_ids.pop("labels")
                logits = model(**input_ids, return_logits=True).logits
                loss = criterion(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
            else:
                input_ids = input_ids.to(accelerator.device)
                loss = model(input_ids, labels=input_ids).loss
            accelerator.backward(loss)
            num_batch += 1
    grads = {
        name: (accelerator.reduce(param.grad, reduction="mean") / num_batch) for name, param in model.named_parameters() if param.grad is not None
    }
    model.zero_grad()
    if prepare:
        del model, loader
        accelerator.free_memory()
    return grads


def get_grad_time_level_averaged_ddp(
    model_ckpt_list: List[str], loader: DataLoader, accelerator: Accelerator, prepare: bool = True, verbose: bool = False
) -> Dict[str, Tensor]:
    """
    求model_ckpt_list的梯度，并average
    我会用这种方法来求river上的梯度。
    """
    grads = []
    pbar = tqdm(model_ckpt_list) if verbose else model_ckpt_list
    for ckpt_path in pbar:
        disable_progress_bar()
        model = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16, device_map="cpu")
        enable_progress_bar()
        grads.append(get_grad_ddp(model, loader, accelerator, prepare, verbose=False))
    # average_gradient
    averaged_grads = dict()
    for name in grads[0].keys():
        averaged_grads[name] = torch.stack([grad[name] for grad in grads]).mean(dim=0)
    return averaged_grads


def get_gradient_signal_to_noise_ratio(
    model: PreTrainedModel,
    loader: DataLoader,
    batch_sizes: List[int] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
    num_batches: int = 10,
    ddp: bool = False,
    accelerator: Accelerator = None,
    verbose: bool = True,
    num_workers: int = 4,
):
    verbose = verbose and (not ddp or accelerator.is_main_process)
    inputs, results = [], dict()
    loader = iter(loader)
    while len(inputs) < batch_sizes[-1] * num_batches:
        input_ids = next(loader)  # B, L
        inputs += list(input_ids.split(1, dim=0))
    inputs = [input_ids.squeeze() for input_ids in inputs]  # L
    pbar = tqdm(batch_sizes) if verbose else batch_sizes
    for batch_size in pbar:
        if verbose:
            print(f"calculating the gradient similarity for batch size {batch_size}")
        cur_batch_size_inputs = inputs[: batch_size * num_batches]
        cur_batch_size_inputs = [cur_batch_size_inputs[i * batch_size : (i + 1) * batch_size] for i in range(num_batches)]  # List[List[Tensor]]
        cur_batch_size_loaders = [DataLoader(batch, batch_size=4, num_workers=num_workers) for batch in cur_batch_size_inputs]
        if ddp:
            batch_grads = [get_grad_ddp(model, batch, accelerator, verbose=False) for batch in cur_batch_size_loaders]  # List[Dict]
            similarities, gradient_similarity = large_model_similarity_gram(batch_grads)[:2] if accelerator.is_main_process else (0, 0)
        else:
            batch_grads = [get_grad(model, batch, verbose=False) for batch in cur_batch_size_loaders]  # List[Dict]
            similarities, gradient_similarity = large_model_similarity_gram(batch_grads)[:2]
        results[batch_size] = gradient_similarity
        if verbose:
            print(f"the gradient similarity for batch size {batch_size} is {gradient_similarity}, the similarities are {similarities}")
    return results


def gradient_similarity_of_two_loaders_with_different_batch_size(
    model: PreTrainedModel or List[str],
    loader1: DataLoader,
    loader2: DataLoader,
    accelerator: Accelerator = None,
    batch_sizes: List[int] = [128, 256, 512, 1024, 2048, 4096],  # 真正的batch size，即所有卡总共的batch size
    num_repeats: int = 10,
    cycle_loaders: bool = False,
) -> List[int]:
    """
    当model是PreTrainedModel时，计算loader1和loader2的gradient similarity。
    当model是List[str]时，梯度是在这些checkpoint上求average的，然后再计算的loader1和loader2的gradient similarity。
    """
    verbose = not accelerator or accelerator.is_main_process
    # Step 1. Convert to list
    loader1, loader2 = (cycle(loader1), cycle(loader2)) if cycle_loaders else (iter(loader1), iter(loader2))
    num_gpus = 1 if not accelerator else accelerator.num_processes
    loader1_list, loader2_list = [], []
    while len(loader1_list) < batch_sizes[-1] * num_repeats:
        input_ids = next(loader1)  # B, L
        loader1_list += list(input_ids.split(1, dim=0))
        input_ids = next(loader2)  # B, L
        loader2_list += list(input_ids.split(1, dim=0))
    loader1_list = [i.squeeze(0) for i in loader1_list[: batch_sizes[-1] * num_repeats]]
    loader2_list = [i.squeeze(0) for i in loader2_list[: batch_sizes[-1] * num_repeats]]
    # Step 2. Eval
    results = []
    pbar = tqdm(batch_sizes) if verbose else batch_sizes
    for batch_size in pbar:
        if verbose:
            print(f"batch_size: {batch_size}")
        cur_batch_size_results = []
        for num_repeat in range(num_repeats):
            loader1 = DataLoader(loader1_list[num_repeat * batch_size : (num_repeat + 1) * batch_size], batch_size=min(batch_size // num_gpus, 2))
            loader2 = DataLoader(loader2_list[num_repeat * batch_size : (num_repeat + 1) * batch_size], batch_size=1)
            if isinstance(model, PreTrainedModel):
                model.eval()
                grads1 = get_grad_ddp(model, loader1, accelerator=accelerator) if accelerator else get_grad(model, loader1)
                grads2 = get_grad_ddp(model, loader2, accelerator=accelerator) if accelerator else get_grad(model, loader2)
            else:
                assert isinstance(model, list)
                grads1 = get_grad_time_level_averaged_ddp(model, loader1, accelerator=accelerator, prepare=True, verbose=verbose)
                grads2 = get_grad_time_level_averaged_ddp(model, loader2, accelerator=accelerator, prepare=True, verbose=verbose)
            grad_sim = large_model_similarity(grads1, grads2)[0] if verbose else 0
            cur_batch_size_results.append(grad_sim)
            print(cur_batch_size_results)
        cur_batch_size_results = sum(cur_batch_size_results) / num_repeats
        if verbose:
            print(f"grad_sim: {cur_batch_size_results}")
        results.append(cur_batch_size_results)
    return results


def gradient_similarity_between_loader_and_a_bunch_of_loader(
    model: PreTrainedModel,
    training_loader: DataLoader,
    test_loader_list: List[DataLoader],
    accelerator: Accelerator = None,
    batch_size: int = 4096,
    num_repeats: int = 10,
    cycle_loaders: bool = False,
) -> List[int]:
    """
    这个函数做的优化：一般来说我比较感兴趣training set和downstream的gradient similarity。
    这种情况下downstream loader一般有很多个，而training loader就一个。
    这个函数避免了training loader的梯度被反复计算。
    """
    verbose = not accelerator or accelerator.is_main_process
    # Step 1. Convert to list
    loader1 = cycle(training_loader) if cycle_loaders else training_loader
    test_loader_list = [cycle(test_loader) if cycle_loaders else test_loader for test_loader in test_loader_list]
    results = []
    loader1_list = []
    while len(loader1_list) < batch_size * num_repeats:
        input_ids = next(loader1)  # B, L
        loader1_list += list(input_ids.split(1, dim=0))
    loader1_list = [i.squeeze(0) for i in loader1_list[: batch_size * num_repeats]]
    # loader 1 grads
    loader1_grads = []
    for num_repeat in tqdm(range(num_repeats)):
        cur_loader = DataLoader(loader1_list[num_repeat * batch_size : (num_repeat + 1) * batch_size], batch_size=min(batch_size, 2))
        grads1 = get_grad_ddp(model, cur_loader, accelerator=accelerator) if accelerator else get_grad(model, cur_loader, verbose=True)
        loader1_grads.append(grads1)
    for loader2 in tqdm(test_loader_list):
        loader2_list = []
        while len(loader2_list) < batch_size * num_repeats:
            input_ids = next(loader2)  # B, L
            loader2_list += list(input_ids.split(1, dim=0))
        loader2_list = [i.squeeze(0) for i in loader2_list[: batch_size * num_repeats]]
        # Step 2. Eval
        model.eval()
        cur_batch_size_results = []
        for num_repeat in range(num_repeats):
            cur_loader = DataLoader(loader2_list[num_repeat * batch_size : (num_repeat + 1) * batch_size], batch_size=1)  # GSM8k长度不一致
            grads2 = get_grad_ddp(model, cur_loader, accelerator=accelerator) if accelerator else get_grad(model, cur_loader)
            grads1 = loader1_grads[num_repeat]
            grad_sim = large_model_similarity(grads1, grads2, device=model.device)[0] if verbose else 0
            cur_batch_size_results.append(grad_sim)
        cur_batch_size_results = sum(cur_batch_size_results) / num_repeats
        if verbose:
            print(f"grad_sim: {cur_batch_size_results}")
        results.append(cur_batch_size_results)
    return results
