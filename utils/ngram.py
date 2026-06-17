import re
import os
import json
from torch.utils.data import Dataset
from typing import List, Callable
from tqdm import tqdm
from collections import Counter


__all__ = ["count_string_frequency", "NGramCounter"]


def count_string_frequency(
    dataset: Dataset,
    patterns: List[str],
    get_strings_from_batch: Callable[[dict], List[str]],
    mode: str = "absolute_time",
    num_proc: int = 16,
) -> dict:
    """
    Count the frequency of each string in the dataset.
    Returns:
        A dictionary mapping each string to its frequency in the dataset.
    """
    assert mode in ["absolute_time", "num_instance"]

    def count_frequency_one_batch(items):
        messages = get_strings_from_batch(items)
        results = dict.fromkeys(patterns, 0)
        for message in messages:
            for pattern in patterns:
                if mode == "absolute_time":  # 加在该段文本中出现的绝对次数
                    results[pattern] += message.count(pattern)
                elif mode == "num_instance" and pattern in message:  # 出现则+1，否则不变
                    results[pattern] += 1
        return {k: [v] for k, v in results.items()}

    counting_dataset = dataset.map(count_frequency_one_batch, batched=True, num_proc=num_proc, remove_columns=dataset.column_names)
    results = dict.fromkeys(patterns, 0)
    for item in tqdm(counting_dataset):
        for pattern in patterns:
            results[pattern] += item[pattern]
    return results


"""
get一个dataset中的ngram
"""


class NGramCounter:
    def __init__(
        self,
        get_strings_from_batch: Callable[[dict], List[str]],
        N: int = 5,
        K: int = 10000,
        MAP_BATCH_SIZE: int = 1000,
        NUM_WORKERS: int = 16,
        KEY_DELIMITER: str = "\t",
    ):
        self.N = N
        self.K = K
        self.get_strings_from_batch = get_strings_from_batch
        self.MAP_BATCH_SIZE = MAP_BATCH_SIZE
        self.NUM_WORKERS = NUM_WORKERS
        self.KEY_DELIMITER = KEY_DELIMITER
        self.CHINESE_PATTERN = re.compile(r'[\u4e00-\u9fff]')

    def bad_feature(self, v):
        v = v.replace(self.KEY_DELIMITER, " ")
        if self.CHINESE_PATTERN.search(v):
            return True
        bad_list = ["你好", "请问", "您好", "我会尽力", "您", "你可以", "我会帮你", "请你", "这样我", "告诉我", "Cannot Tell"]
        if any(bad in v for bad in bad_list) or len(v) > 100:
            return True
        if any(str(i) in v for i in range(10)):
            return True
        # latex筛掉
        if any([i in v for i in ["_", "frac", "\sum", "mathbb", "mathbf", "leq", "mathcal", "array", "lambda", "sqrt"]]):
            return True
        words = v.split(" ")
        if "x" in words or "y" in words or "f" in words or "n" in words or "b" in words or "c" in words:
            return True
        if len(set(words)) == 1:
            return True
        return False

    def simple_word_tokenizer(self, text):
        text = text.lower()
        return re.findall(r"\b\w+\b", text)

    def generate_ngrams_as_str_keys(self, words):
        slices = (words[i:] for i in range(self.N))
        ngram_generator = zip(*slices)
        for ngram_tuple in ngram_generator:
            now = self.KEY_DELIMITER.join(ngram_tuple)
            if not self.bad_feature(now):
                yield now

    def process_batch_and_get_str_key_counts(self, batch):
        """
        (Stage 1) Map + Local Reduce
        将原始文本批次转换为局部的 Word N-gram Counter[str, int]。
        """
        texts = self.get_strings_from_batch(batch)
        batch_counter = Counter()
        processed_in_batch = 0

        for text in texts:
            words = self.simple_word_tokenizer(text)
            if len(words) < self.N:
                continue
            current_ngrams_str_keys = self.generate_ngrams_as_str_keys(words)
            batch_counter.update(current_ngrams_str_keys)
            processed_in_batch += 1

        if batch_counter:
            counter_json_string = json.dumps(batch_counter)
        else:
            counter_json_string = "{}"

        return {"counter_json": [counter_json_string], "processed_count": [processed_in_batch]}

    def compute_ngram_of_given_dataset(self, dataset: Dataset, saving_dir: str, name: str):
        os.makedirs(saving_dir, exist_ok=True)
        print(f"分析数据集 {dataset}")
        # --- 1. Stage 1 Map (文本 -> 部分 Word Counters[str, int]) ---
        print(f"--- 1. 开始第一阶段 Map (Word Tokenize & Local Count) ---")
        mapped_dataset = dataset.map(
            self.process_batch_and_get_str_key_counts,
            batched=True,
            batch_size=self.MAP_BATCH_SIZE,
            num_proc=self.NUM_WORKERS,
            remove_columns=dataset.column_names,
            load_from_cache_file=False,
        )
        print("Map/Local Reduce 阶段 1 完成。")
        print(f"聚合数据集包含 {len(mapped_dataset)} 个部分计数结果。")

        # --- 2. Final Reduce 阶段 (串行, 但 I/O 很快) ---
        print(f"--- 2. Final Reduce 阶段 (聚合 {len(mapped_dataset)} 个部分结果) ---")
        final_ngram_counts = Counter()
        for idx, row in enumerate(tqdm(mapped_dataset, desc="聚合 partial counters 中")):
            # 1. row['counter_json'] 是 str (被 pyarrow 解包了)
            json_string = row["counter_json"]  # <-- *** 修复：移除了 [0] ***
            # 2. 用 json.loads() 将 str 解析为 dict
            partial_dict = json.loads(json_string)
            # 3. 更新 Counter
            final_ngram_counts.update(partial_dict)
            if idx > 144:
                break

        print(f"\n--- 处理完成 ---")
        print(f"总共找到 {len(final_ngram_counts)} 种不同的 {self.N}-grams。")

        # --- 3. 打印结果 (修改为 JSON) ---
        top_k_ngrams = final_ngram_counts.most_common(self.K)
        print(f"\n--- Top-{self.K} {self.N}-grams 及其频率 ---")
        output_filename_json = os.path.join(saving_dir, f"{name}_top_{self.K}_{self.N}_grams_analysis_WORDS.json") 
        print(f"正在将结果保存到 {output_filename_json} ...")

        # 2. 准备元数据 (Metadata)
        metadata = {
            "analysis_info": f"Top-{self.K} {self.N}-grams (Words)",
            "N_value": self.N,
            "K_value": self.K,
            "total_unique_ngrams_found": len(final_ngram_counts),
            "note": "结果是*近似值*，因为只分析了前 145 个批次。",  # (基于你上个脚本的逻辑)
        }

        # 3. 准备结果列表
        results_list = []
        # 遍历你的 top_k 列表 (这已经是有序的)
        for rank, (ngram_str_key, frequency) in enumerate(top_k_ngrams, 1):
            ngram_tuple = tuple(ngram_str_key.split(self.KEY_DELIMITER))
            ngram_str_decoded = " ".join(ngram_tuple)

            # 创建一个字典来代表这一行结果
            entry = {
                "rank": rank,
                "ngram_tuple": ngram_tuple,  # e.g., ("a", "b", "c", "d", "e")
                "ngram_readable": ngram_str_decoded,  # e.g., "a b c d e"
                "frequency": frequency,
                "raw_key": ngram_str_key,  # e.g., "a\tb\tc\td\te"
            }
            results_list.append(entry)

            # 仍然在控制台打印，方便你实时查看
            print(f"{rank}. {ngram_tuple} -> '{ngram_str_decoded}'")
            print(f"频率: {frequency}")

        # 4. 组合成最终的 JSON 对象
        final_json_output = {"metadata": metadata, "top_k_results": results_list}

        # 5. 写入 JSON 文件
        with open(output_filename_json, "w", encoding="utf-8") as f:
            # indent=2 使得 JSON 文件可读性强 (pretty-print)
            # ensure_ascii=False 确保中文（如果 n-gram 里有的话）能正确显示
            json.dump(final_json_output, f, indent=2, ensure_ascii=False)

        print(f"结果已成功保存到 {output_filename_json}")
