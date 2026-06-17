import torch
from torch.nn.utils.rnn import pad_sequence
from datasets import Dataset, IterableDataset
from transformers import PreTrainedTokenizer
from functools import partial


__all__ = [
    "tokenize_and_split_dataset",
    "collate_fn_just_input_ids",
    "collate_fn_already_same_shape",
    "collate_fn_not_already_same_shape",
]


def tokenize_function(examples, tokenizer: PreTrainedTokenizer):
    texts_with_eos = [text + tokenizer.eos_token for text in examples["text"]]
    result = tokenizer(texts_with_eos)
    result = dict(input_ids=result["input_ids"])  # 只取input_ids
    return result


def group_texts(examples, block_size=1024):
    all_input_ids = []
    for input_ids in examples["input_ids"]:
        all_input_ids += input_ids
    total_length = (len(all_input_ids) // block_size) * block_size
    result = [all_input_ids[i : i + block_size] for i in range(0, total_length, block_size)]
    result = dict(input_ids=result)
    return result


def tokenize_and_split_dataset(dataset: Dataset, tokenizer: PreTrainedTokenizer, block_size: int = 1024, num_proc: int = None) -> Dataset:
    if isinstance(dataset, IterableDataset):
        tokenized_datasets = dataset.map(partial(tokenize_function, tokenizer=tokenizer), batched=True, remove_columns=["text"])
    else:
        tokenized_datasets = dataset.map(partial(tokenize_function, tokenizer=tokenizer), batched=True, remove_columns=["text"], num_proc=num_proc)
    # columns_to_remove = [col for col in tokenized_datasets.column_names if col != "input_ids"]
    if isinstance(dataset, IterableDataset):
        final = tokenized_datasets.map(partial(group_texts, block_size=block_size), batched=True)
    else:
        final = tokenized_datasets.map(partial(group_texts, block_size=block_size), batched=True, num_proc=num_proc)
    return final


def collate_fn_just_input_ids(batch_list):
    input_ids_list = [item["input_ids"] for item in batch_list]
    return torch.tensor(input_ids_list)


def collate_fn_already_same_shape(batch_list):
    input_ids = torch.tensor([item["input_ids"] for item in batch_list])
    attention_mask = torch.tensor([item["attention_mask"] for item in batch_list])
    labels = torch.tensor([item["labels"] for item in batch_list])
    result = dict(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    return result


def collate_fn_not_already_same_shape(batch_list, tokenizer: PreTrainedTokenizer):
    # 1. 提取出各自的列表，并重新转换回 PyTorch Tensor
    # 强制指定 dtype=torch.long，防止某些情况下类型推断错误
    input_ids_list = [torch.tensor(item["input_ids"], dtype=torch.long) for item in batch_list]
    attention_mask_list = [torch.tensor(item["attention_mask"], dtype=torch.long) for item in batch_list]
    labels_list = [torch.tensor(item["labels"], dtype=torch.long) for item in batch_list]

    # 2. 执行 Padding
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    padded_input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=pad_id)
    padded_attention_mask = pad_sequence(attention_mask_list, batch_first=True, padding_value=0)
    padded_labels = pad_sequence(labels_list, batch_first=True, padding_value=-100)

    # 3. 返回字典
    return {
        "input_ids": padded_input_ids, 
        "attention_mask": padded_attention_mask, 
        "labels": padded_labels
    }