import os
import time
from datasets import load_dataset, interleave_datasets, IterableDataset
from tqdm import tqdm
from transformers import PreTrainedTokenizer
from .utils import tokenize_and_split_dataset


__all__ = ["get_olmo2_data_kaiyue_mixture", "get_olmo2_data_kaiyue_mixture_from_tokenized"]


def get_olmo2_pretrain_data_official():
    dataset = load_dataset("allenai/olmo-mix-1124", streaming=True)["train"]
    return dataset


def get_olmo2_data_kaiyue_mixture(
    tokenizer: PreTrainedTokenizer,
    base_path: str = "/your_data_path/olmo_data/kaiyue_mixture",
    block_size: int = 4096,  # 4096 is right
):
    start_time = time.time()
    # 250B
    starcoderdata = load_dataset(
        "parquet",
        data_files={
            "train": [
                os.path.join(base_path, "starcoderdata_shuffled", i)
                for i in os.listdir(os.path.join(base_path, "starcoderdata_shuffled"))
            ]
        },
        streaming=True,
    )["train"]
    starcoderdata = starcoderdata.rename_column("content", "text")
    print("finish loading starcoderdata, use time: ", time.time() - start_time)
    # 55B，真有测试集
    proof_pile_2 = load_dataset(
        "parquet",
        data_files={
            "train": [
                os.path.join(base_path, "proof_pile_2_shuffled", i)
                for i in os.listdir(os.path.join(base_path, "proof_pile_2_shuffled"))
            ]
        },
        streaming=True,
    )["train"]
    proof_pile_2 = proof_pile_2.remove_columns(["meta"])
    print("finish loading proof_pile_2, use time: ", time.time() - start_time)
    # 4T，只有训练集
    dclm = load_dataset(os.path.join(base_path, "dclm"), streaming=True)["train"]
    dclm = dclm.remove_columns(["url", "id", "language", "language_score", "fasttext_score"])
    # dclm = proof_pile_2
    print("finish loading dclm, use time: ", time.time() - start_time)
    datasets = [dclm, starcoderdata, proof_pile_2]
    # 每个source自己先concatenate，然后再mix
    datasets = [tokenize_and_split_dataset(dataset, tokenizer, block_size=block_size) for dataset in datasets]
    ratios = [3.8, 0.25, 0.055]
    probabilities = [i / sum(ratios) for i in ratios]

    combined_dataset = interleave_datasets(
        datasets,
        probabilities=probabilities,
        seed=42,  # 设置种子以便复现
        stopping_strategy="first_exhausted",  # TODO: 修改下这个
    )
    print("finish interleave_datasets, use time: ", time.time() - start_time)
    return combined_dataset


def get_olmo2_data_kaiyue_mixture_from_tokenized(
    base_path: str = "/your_data_path/olmo_data/kaiyue_mixture",
    budget: int = None,
):
    start_time = time.time()
    # 250B
    star_coder_path = os.path.join(base_path, "starcoderdata_shuffled_tokenized")
    starcoderdata = load_dataset(
        "parquet",
        data_files={"train": [os.path.join(star_coder_path, i) for i in os.listdir(star_coder_path)]},
        streaming=True,
    )["train"]
    print("finish loading starcoderdata, use time: ", time.time() - start_time)
    # 55B，真有测试集
    proof_pile_2_path = os.path.join(base_path, "proof_pile_2_shuffled_tokenized")
    proof_pile_2 = load_dataset(
        "parquet",
        data_files={"train": [os.path.join(proof_pile_2_path, i) for i in os.listdir(proof_pile_2_path)]},
        streaming=True,
    )["train"]
    print("finish loading proof_pile_2, use time: ", time.time() - start_time)
    # 4T，只有训练集
    dclm_path = os.path.join(base_path, "dclm_tokenized")
    if budget is None:
        dclm = load_dataset(
            "parquet",
            data_files={"train": [os.path.join(dclm_path, i) for i in os.listdir(dclm_path)]},
            streaming=True,
        )["train"]
    else:
        dclm = load_dataset(
            "parquet",
            data_files={"train": [os.path.join(dclm_path, f"{i}.parquet") for i in range(budget)]},
            streaming=True,
        )["train"]
    print("finish loading dclm, use time: ", time.time() - start_time)
    # Step 4. concatenate
    datasets = [dclm, starcoderdata, proof_pile_2]
    ratios = [3.8, 0.25, 0.055]
    probabilities = [i / sum(ratios) for i in ratios]
    combined_dataset = interleave_datasets(
        datasets,
        probabilities=probabilities,
        seed=42,  # 设置种子以便复现
        stopping_strategy="first_exhausted",  # TODO: 修改下这个
    )
    print("finish interleave_datasets, use time: ", time.time() - start_time)
    return combined_dataset
