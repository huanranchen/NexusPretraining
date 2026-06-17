import os
import time
from datasets import load_dataset, interleave_datasets, IterableDataset
from tqdm import tqdm
from transformers import PreTrainedTokenizer
from .utils import tokenize_and_split_dataset


__all__ = ["get_olmo_ct_data_combined_dataset"]

"""
Source	50B		100B		300B	
Source %	Mix %	Source %	Mix %	Source %	Mix %
DCLM Baseline	3.23	47.2	6.85	50.2	20.78	51.9
FLAN	50.0	16.6	100	16.7	200	11.3
pes2o	5.15	5.85	16.7	9.52	100	19.4
Wiki	100	7.11	100	3.57	400	4.86
StackExchange	100	2.45	200	2.47	400	1.68
Stage 2 Math	100	20.8	200	17.5	400	10.8
"""
dataset_ratios_50b_mixture = dict(dclm=47.2, flan=16.6, pes2o=5.85, wiki=7.11, stackexchange=2.45, math=20.8)
dataset_ratios_100b_mixture = dict(dclm=50.2, flan=16.7, pes2o=9.52, wiki=3.57, stackexchange=2.47, math=17.5)
dataset_ratios_300b_mixture = dict(dclm=51.9, flan=11.3, pes2o=19.4, wiki=4.86, stackexchange=1.68, math=10.8)

dataset_ratios_configs = {"50b": dataset_ratios_50b_mixture, "100b": dataset_ratios_100b_mixture, "300b": dataset_ratios_300b_mixture}


def get_olmo_ct_data_combined_dataset(
    tokenizer: PreTrainedTokenizer,
    base_path: str = "/your_data_path/olmo_data/mt_mixture/qwen_tokenized/",
    block_size: int = 4096,
    dataset_ratios_config: str = "50b",
    tokenize_and_split: bool = True,
):
    assert dataset_ratios_config in dataset_ratios_configs, f"dataset_ratios_config {dataset_ratios_config} not found"
    dataset_ratios = dataset_ratios_configs[dataset_ratios_config]
    datasets_names = os.listdir(base_path)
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
    print("streaming dataset created")
    # 每个source自己先concatenate，然后再mix
    if tokenize_and_split:
        datasets = [tokenize_and_split_dataset(dataset, tokenizer, block_size=block_size) for dataset in datasets]
    ratios = [dataset_ratios[name] for name in datasets_names]
    probabilities = [i / sum(ratios) for i in ratios]
    combined_dataset = interleave_datasets(
        datasets,
        probabilities=probabilities,
        seed=42,  # 设置种子以便复现
        stopping_strategy="first_exhausted",  # TODO: 修改下这个
    )
    return combined_dataset
