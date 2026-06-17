import torch
import os
from transformers import AutoTokenizer, LlamaForCausalLM, LlamaConfig
from data import collate_fn_just_input_ids, get_nvidia_nemotroncc_combined_dataset
from trainers import StandardTrainer
from optimizers import AdamW
from optimizers import WSD
from torch.utils.data import DataLoader

os.environ["TOKENIZERS_PARALLELISM"] = "false"

"""
NCCL_DEBUG=WARN accelerate launch --mixed_precision=bf16 --main_process_port 12300 train_1b.py  
"""

initial_step = 1
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)
# Step 1. Defining Model
config = LlamaConfig(
    vocab_size=tokenizer.vocab_size + 100,
    hidden_size=1024,
    intermediate_size=4096,
    num_attention_heads=16,
    num_key_value_heads=16,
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
whole_set = get_nvidia_nemotroncc_combined_dataset(
    tokenizer,
    "/your_data_path/nvidia_data/nvidia_text_qwen_tokenized",
    tokenize_and_split=False,
)
train_set = whole_set.skip(8192)
test_set = whole_set.take(8192)
print(train_set, test_set)
effective_batch_size = 128  
batch_size = 4
train_loader = DataLoader(train_set, batch_size=batch_size, collate_fn=collate_fn_just_input_ids, num_workers=2)
test_loader = DataLoader(test_set, batch_size=batch_size, collate_fn=collate_fn_just_input_ids, num_workers=2)

# Step 3: Defining Training Hyperparameters
non_decay_training_step = 80000 
decay_step = 20000
total_training_steps = non_decay_training_step + decay_step
lr = 2e-3
optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.2, betas=(0.9, 0.95), eps=1e-10)  
trainer = StandardTrainer(
    model,
    optimizer,
    None,
    project_name="Nexus-D8CT-SmallModelScaling",
    run_name=f"520m-Adam-BS128-LR{lr}",
)
scheduler = WSD(optimizer, warmup_steps=0, decay_start_steps=non_decay_training_step, total_training_steps=total_training_steps)
trainer.scheduler = scheduler

# Step 4: Training
num_gpus = torch.distributed.get_world_size()
print(f"num GPUS: ", num_gpus)
print("=" * 20)
trainer.train(
    train_loader,
    test_loader,
    gradient_accumulation_steps=effective_batch_size // batch_size // num_gpus,
    eval_freq=500,
    initial_step=initial_step + 1 if initial_step > 1 else initial_step,
    num_training_steps=total_training_steps,
    save_optimizer_state=True,
)
