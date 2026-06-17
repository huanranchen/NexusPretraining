import torch
import os
import argparse
from transformers import AutoTokenizer, LlamaForCausalLM, LlamaConfig
from data import collate_fn_just_input_ids, get_nvidia_nemotroncc_combined_dataset
from trainers import NexusTrainer
from torch.utils.data import DataLoader

"""
NCCL_DEBUG=WARN accelerate launch --mixed_precision=bf16 --main_process_port 12300 train_l1b_cwa.py  --model_size=300m
0是标准CWA，应该和CWA结果相同。1是只有cosine similarity没grad
"""

os.environ["TOKENIZERS_PARALLELISM"] = "false"

model_config = {
    "1.2b": dict(hidden_size=1536, intermediate_size=6144, num_attention_heads=24, num_key_value_heads=24),
    "520m": dict(hidden_size=1024, intermediate_size=4096, num_attention_heads=16, num_key_value_heads=16),
    "300m": dict(hidden_size=768, intermediate_size=3072, num_attention_heads=12, num_key_value_heads=12),
    "130m": dict(hidden_size=512, intermediate_size=2048, num_attention_heads=8, num_key_value_heads=8),
}

parser = argparse.ArgumentParser()
parser.add_argument("--inner_lr", type=float, default=0.1)
parser.add_argument("--cwa_weight", type=float, default=0.0)
parser.add_argument("--cwa_accumulation_steps", type=int, default=2)
parser.add_argument("--model_size", type=str, default="1.2b")

args = parser.parse_args()
model_size, inner_lr, cwa_weight, cwa_accumulation_steps = args.model_size, args.inner_lr, args.cwa_weight, args.cwa_accumulation_steps
print("cwa config: inner_lr: {}, cwa_weight: {}, cwa_accumulation_steps: {}".format(inner_lr, cwa_weight, cwa_accumulation_steps))

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)
# Step 1. Defining Model
config = LlamaConfig(
    vocab_size=tokenizer.vocab_size + 100,
    **model_config[model_size],
    num_layers=32,
    attn_implementation="flash_attention_2",
)
model = LlamaForCausalLM._from_config(config, torch_dtype=torch.float32)
num_param = sum(p.numel() for p in model.parameters())
print(
    f"num_param: {num_param}, param without embedding: {num_param - 2* config.vocab_size * config.hidden_size}, ",
    f"which is {(num_param - 2* config.vocab_size * config.hidden_size)/1024**2}M",
)
model.gradient_checkpointing_enable()

# Step 2: Get Dataset and Loaders
whole_set = get_nvidia_nemotroncc_combined_dataset(   # Please use your pretraining dataset
    tokenizer,
    "/your_data_path/nvidia_data/nvidia_text_qwen_tokenized",
    tokenize_and_split=False,
)
train_set = whole_set.skip(8192)
test_set = whole_set.take(8192)
print(train_set, test_set)
effective_batch_size = 256  # 256 * 4k = 1M tokens/batch
batch_size = 1 if model_size == "1.2b" else 4
train_loader = DataLoader(train_set, batch_size=batch_size, collate_fn=collate_fn_just_input_ids, num_workers=2)
test_loader = DataLoader(test_set, batch_size=batch_size, collate_fn=collate_fn_just_input_ids, num_workers=2)

# Step 3: Defining Training Hyperparameters
chinchila_budget = 8 if model_size == "1.2b" else 4
non_decay_training_step = 10000 * chinchila_budget  # Per Chinchila: 500M size * 20 Chichinla  = 10B tokens,  10B/1M = 10 000 steps
decay_step = 10000
total_training_steps = non_decay_training_step + decay_step
outer_lr = 2e-3
trainer = NexusTrainer(
    model,
    inner_lr,
    outer_lr,
    project_name="Nexus-Nexus",
    run_name=f"{model_size}-{cwa_weight}xCWA-Accumulation{cwa_accumulation_steps}-SGD-LR{outer_lr}-InnerLR{inner_lr}-WSD",
    mode="cosine",
    cwa_weight=cwa_weight,
    total_training_steps=total_training_steps,
    decay_start_steps=non_decay_training_step,
)

# Step 4: Training
num_gpus = torch.distributed.get_world_size()
print(f"num GPUS: ", num_gpus)
print("=" * 20)
trainer.train(
    train_loader,
    test_loader,
    gradient_accumulation_steps=effective_batch_size / batch_size / num_gpus,
    eval_freq=1000,
    initial_step=1,
    save_optimizer_state=True,
    cwa_inner_accumulation_steps=cwa_accumulation_steps,
)

