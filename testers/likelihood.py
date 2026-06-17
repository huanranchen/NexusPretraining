import torch
import math
from transformers import PreTrainedModel, PreTrainedTokenizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from accelerate import Accelerator


__all__ = ["compute_likelihood_and_perplexity", "compute_likelihood_and_perplexity_ddp"]


@torch.no_grad()
def compute_likelihood_and_perplexity(model: PreTrainedModel, loader: DataLoader, verbose: bool = False):
    total_nll, total_perplexity, total_count = 0, 0, 0
    criterion = torch.nn.CrossEntropyLoss()
    loader = tqdm(loader) if verbose else loader
    for input_ids in loader:
        if isinstance(input_ids, dict):
            input_ids = {k: v.to(model.device) for k, v in input_ids.items()}
            labels = input_ids.pop("labels")
            logits = model(**input_ids, return_logits=True).logits
            loss = criterion(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        else:
            input_ids = input_ids.to(model.device)
            # logits = model(input_ids, return_logits=True).logits
            # loss = criterion(logits[:, :-1].reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1))
            loss = model(input_ids, labels=input_ids).loss
        perplexity = torch.exp(loss)
        total_nll += loss.item()
        total_perplexity += perplexity.item()
        total_count += 1
    avg_nll, avg_perplexity = total_nll / total_count, total_perplexity / total_count
    if verbose:
        print(f"loss: {avg_nll:.4f}, perplexity: {avg_perplexity:.4f}")
    return avg_nll, avg_perplexity


@torch.no_grad()
def compute_likelihood_and_perplexity_ddp(
    model: PreTrainedModel,
    loader: DataLoader,
    accelerator: Accelerator,
    verbose: bool = False,
    prepare: bool = True,
):
    total_nll, total_perplexity, total_count = 0, 0, 0
    criterion = torch.nn.CrossEntropyLoss()
    if prepare:
        model, loader = accelerator.prepare(model, loader)
    loader = tqdm(loader) if verbose else loader
    for input_ids in loader:
        if isinstance(input_ids, dict):
            input_ids = {k: v.to(model.device) for k, v in input_ids.items()}
            labels = input_ids.pop("labels")
            logits = model(**input_ids, return_logits=True).logits
            loss = criterion(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        else:
            input_ids = input_ids.cuda()
            # logits = model(input_ids, return_logits=True).logits
            # loss = criterion(logits[:, :-1].reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1))
            loss = model(input_ids, labels=input_ids).loss
        loss = accelerator.reduce(loss, reduction="mean").item()
        perplexity = math.exp(loss)
        total_nll += loss
        total_perplexity += perplexity
        total_count += 1
    avg_nll, avg_perplexity = total_nll / total_count, total_perplexity / total_count
    if verbose:
        print(f"loss: {avg_nll:.4f}, perplexity: {avg_perplexity:.4f}")
    return avg_nll, avg_perplexity
