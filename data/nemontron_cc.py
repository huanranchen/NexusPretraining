import os
import glob
import random
from datasets import load_dataset, interleave_datasets, IterableDataset
from tqdm import tqdm
from transformers import PreTrainedTokenizer
from .utils import tokenize_and_split_dataset


__all__ = ["get_nvidia_nemotroncc_combined_dataset"]


dataset_ratios = {
    "Nemotron-CC-Math-v1": 9.5,
    "Nemotron-CC-v2/High-Quality-Synthetic": 21,
    "Nemotron-CC-v2/High-Quality": 16,
    "Nemotron-Pretraining-Code-v1": 20,
    "Nemotron-Pretraining-SFT-v1/Nemotron-SFT-Code": 4.4,
    "Nemotron-Pretraining-SFT-v1/Nemotron-SFT-General": 14.5, # 用这个代替了stem-sft
}


def get_nvidia_nemotroncc_combined_dataset(
    tokenizer: PreTrainedTokenizer,
    base_path: str = "/your_data_path/nvidia_data/nvidia_text_qwen_tokenized/",
    block_size: int = 4096,
    tokenize_and_split: bool = True,
    dataset_ratio_config: dict = dataset_ratios,
):
    patterns = [os.path.join(base_path, key, "**", "*.parquet") for key in dataset_ratio_config.keys()]
    files = [sorted(glob.glob(pattern, recursive=True)) for pattern in patterns]
    local_rng = random.Random(42)
    for file_list in files:
        local_rng.shuffle(file_list)
    num_shards = sum([len(file) for file in files])
    print(f"total {len(files)} datasets, {num_shards} shards")
    datasets = [
        load_dataset(
            "parquet",
            data_files={"train": file},
            streaming=True,
        )["train"]
        for file in tqdm(files)
    ]
    print("streaming dataset created")
    if tokenize_and_split:
        datasets = [tokenize_and_split_dataset(dataset, tokenizer, block_size=block_size) for dataset in datasets]
    ratios = list(dataset_ratio_config.values())
    probabilities = [i / sum(ratios) for i in ratios]
    combined_dataset = interleave_datasets(
        datasets,
        probabilities=probabilities,
        seed=42,  # 设置种子以便复现
        stopping_strategy="first_exhausted",  # TODO: 修改下这个
    )
    return combined_dataset


def get_nvidia_nemotroncc_dataset_by_source(
    tokenizer: PreTrainedTokenizer,
    base_path: str = "/your_data_path/nvidia_data/nvidia_text_qwen_tokenized/",
    block_size: int = 4096,
    tokenize_and_split: bool = True,
    exclude_chinese_only_corpus: bool = False,
):
    raise NotImplementedError("")
    datasets_names = os.listdir(base_path)
    if exclude_chinese_only_corpus:
        datasets_names = [name for name in datasets_names if "zh" not in name]
    num_shards = sum([len(os.listdir(os.path.join(base_path, name))) for name in datasets_names])
    print(f"total {len(datasets_names)} datasets, {num_shards} shards")
    datasets = [
        load_dataset(
            "parquet",
            data_files={"train": os.path.join(base_path, name, "*.parquet")},
            streaming=True,
        )["train"]
        for name in tqdm(datasets_names)
    ]
    if tokenize_and_split:
        datasets = [tokenize_and_split_dataset(dataset, tokenizer, block_size=block_size) for dataset in datasets]
    ratios = [dataset_ratios[name] for name in datasets_names]
    probabilities = [i / sum(ratios) for i in ratios]
    for dataset, name in zip(datasets, datasets_names):
        dataset.name = name
    return datasets, probabilities
