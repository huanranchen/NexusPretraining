import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

"""
python3 benchmark_companion_api.py  \ 
    --base_dir=/your_data_path/checkpoints/ \
    --project_name=Nexus-Nexus \
    --run_name=520m-Cosine-Muon-1.0xCWA-CWABatch1-SGD-LR2e-3-InnerLR1e-3-SD
"""


def f(model, tokenizer):
    from data import get_nvidia_nemotroncc_combined_dataset
    from testers.LMEval.cwa_eval import eval_all_cwa_both_benchmark_and_gradient_similarity

    whole_set = get_nvidia_nemotroncc_combined_dataset(   # Please use your pretraining dataset
        tokenizer,
        "/your_data_path/nvidia_data/nvidia_text_qwen_tokenized",
        tokenize_and_split=False,
    )
    return eval_all_cwa_both_benchmark_and_gradient_similarity(model, tokenizer, whole_set)


if __name__ == "__main__":
    import torch
    import argparse
    from trainers import ConcomitantBenchmarkEvaluator
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from testers.LMEval.cwa_eval import eval_all_cwa_for_download

    tokenizer_name = "Qwen/Qwen2.5-0.5B"

    parser = argparse.ArgumentParser()
    parser.add_argument("--project_name", type=str, default="Nexus-Nexus")
    parser.add_argument("--run_name", type=str, required=True, nargs='+')
    parser.add_argument("--base_dir", type=str, default="/your_data_path/checkpoints/")
    parser.add_argument("--no_pre_download", action="store_true")
    args = parser.parse_args()

    base_dir, project_name, run_names = args.base_dir, args.project_name, args.run_name

    print("Evaluating ", run_names)

    def is_eval_function(ckpt_step):
        if ckpt_step < 10000:
            return int(str(ckpt_step)[1:]) == 0  # 只eval 200 400 600 800 1000 2000 3000 ....
        if 10000 <= ckpt_step <= 100000:
            return int(str(ckpt_step)[2:]) == 0
        return int(str(ckpt_step)[3:]) == 0

    # 先下载数据
    if not args.no_pre_download:
        run_name = run_names[0]
        ckpt_name = os.listdir(os.path.join(base_dir, project_name, run_name))[0]
        ckpt_path = os.path.join(base_dir, project_name, run_name, ckpt_name)
        model = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16, device_map="cuda:0")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        for _ in range(10):
            try:
                eval_all_cwa_for_download(model, tokenizer)
                break
            except Exception as e:
                print(e)
                pass
        del model, tokenizer
        torch.cuda.empty_cache()

    for run_name in run_names:
        trainer = ConcomitantBenchmarkEvaluator(project_name=project_name, run_name=run_name, tokenizer=tokenizer_name, use_accelerator=False, base_ckpt_dir=base_dir)
        trainer.evaluate_benchmark(f, num_proc=torch.cuda.device_count(), is_eval_function=is_eval_function)
