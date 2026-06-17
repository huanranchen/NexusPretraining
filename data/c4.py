from datasets import load_dataset, Dataset
from .utils import tokenize_and_split_dataset
from transformers import PreTrainedTokenizer


__all__ = ["get_c4_dataset_from_hf"]


def get_c4_dataset_from_hf(tokenizer: PreTrainedTokenizer, split: str = "validation", block_size: int = 4096, budget: int = 100) -> Dataset:
    assert split in ["train", "validation"]
    dataset = load_dataset("allenai/c4", "en", streaming=True, split=split)
    dataset = dataset.remove_columns(["timestamp", "url"])
    dataset = tokenize_and_split_dataset(dataset, tokenizer, block_size)
    dataset = dataset.take(budget)
    return dataset
