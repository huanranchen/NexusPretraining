import os
import argparse
import torch
from transformers import AutoTokenizer, LlamaForCausalLM, LlamaConfig, Qwen2Config, Qwen2ForCausalLM, AutoModelForCausalLM
from data import collate_fn_just_input_ids, get_nvidia_nemotroncc_combined_dataset
from trainers import StandardTrainer
from optimizers import get_muon_optimizer, WSD, AdamW, get_muon_like_sgdm_optimizer
from torch.utils.data import DataLoader

os.environ["TOKENIZERS_PARALLELISM"] = "false"

"""
NCCL_DEBUG=WARN accelerate launch --mixed_precision=bf16 --main_process_port 12300 train_all_baselines.py  --model_size 520m --optimizer Adam --eval_freq 1000
"""
parser = argparse.ArgumentParser()
parser.add_argument("--model_size", type=str, default="520m", choices=["1.2b", "520m", "300m", "130m", "2.3b"])
parser.add_argument("--optimizer", type=str, default="Adam", choices=["Adam", "Muon", "SGDM", "SGD", "MuonLikeSGDM", "SGDMButEmbedAdam"])
parser.add_argument("--loading_ckpt_dir", type=str, default="/your_data_path/checkpoints/Nexus-RiverLoss/")
parser.add_argument("--total_training_steps", type=int, default=50000)
parser.add_argument("--non_decay_training_step", type=int, default=40000)
parser.add_argument("--eval_freq", type=int, default=1000)
parser.add_argument("--effective_batch_size", type=int, default=256)
parser.add_argument("--initial_step", type=int, default=1)
parser.add_argument("--adam_lr", type=float, default=1e-3)
args = parser.parse_args()
model_size, optimizer_name, ckpt_dir, adam_lr = args.model_size, args.optimizer, args.loading_ckpt_dir, args.adam_lr
total_training_steps, non_decay_training_step, eval_freq = args.total_training_steps, args.non_decay_training_step, args.eval_freq
effective_batch_size, initial_step = args.effective_batch_size, args.initial_step


model_config = {
    "1.2b": dict(hidden_size=1536, intermediate_size=6144, num_attention_heads=24, num_key_value_heads=24),
    "520m": dict(hidden_size=1024, intermediate_size=4096, num_attention_heads=16, num_key_value_heads=16),
    "300m": dict(hidden_size=768, intermediate_size=3072, num_attention_heads=12, num_key_value_heads=12),
    "130m": dict(hidden_size=512, intermediate_size=2048, num_attention_heads=8, num_key_value_heads=8),
}

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)
# Step 1. Defining Model
if initial_step > 1:
    model = AutoModelForCausalLM.from_pretrained(
        os.path.join(ckpt_dir, f"step_{initial_step}"),
        trust_remote_code=True,
        torch_dtype=torch.float32,
        device_map="cpu",
    )
    print(f"Model CKPT Loaded step {initial_step}")
elif model_size == "2.3b":
    config = Qwen2Config.from_pretrained("Qwen/Qwen2.5-3B")
    model = Qwen2ForCausalLM._from_config(config, torch_dtype=torch.float32)
else:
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
whole_set = get_nvidia_nemotroncc_combined_dataset(  # Please use your pretraining dataset
    tokenizer,
    "/your_data_path/nvidia_data/nvidia_text_qwen_tokenized",
    tokenize_and_split=False,
)
train_set = whole_set.skip(8192)
test_set = whole_set.take(8192)
print(train_set, test_set)
batch_size = 4 if model_size != "2.3b" else 1
train_loader = DataLoader(train_set, batch_size=batch_size, collate_fn=collate_fn_just_input_ids, num_workers=2)
test_loader = DataLoader(test_set, batch_size=batch_size, collate_fn=collate_fn_just_input_ids, num_workers=1)

# Step 3: Defining Training Hyperparameters
lr = 2e-3 if model_size != "2.3b" else 1e-3
if optimizer_name == "Adam":
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.2, betas=(0.9, 0.95), eps=1e-10)
    adam_lr = lr
elif optimizer_name == "Muon":
    optimizer = get_muon_optimizer(model, muon_lr=lr, adam_lr=adam_lr, weight_decay=0.1, betas=(0.8, 0.98), verbose=True)
elif optimizer_name == "MuonLikeSGDM":
    optimizer = get_muon_like_sgdm_optimizer(model, muon_lr=lr, adam_lr=adam_lr, weight_decay=0.1, betas=(0.8, 0.98), verbose=True)
elif optimizer_name == "SGDMButEmbedAdam":
    config: dict = {"2d_params": "MuonLikeSGDM", "1d_params": "SGD", "embed_params": "Adam"}
    optimizer = get_muon_like_sgdm_optimizer(model, muon_lr=lr, adam_lr=adam_lr, weight_decay=0.1, betas=(0.8, 0.98), config=config, verbose=True)
elif optimizer_name == "SGDM":
    config: dict = {"2d_params": "MuonLikeSGDM", "1d_params": "SGD", "embed_params": "SGD"}
    optimizer = get_muon_like_sgdm_optimizer(model, muon_lr=lr, adam_lr=adam_lr, weight_decay=0.1, betas=(0.8, 1), config=config, verbose=True)
elif optimizer_name == "SGD":
    config: dict = {"2d_params": "MuonLikeSGDM", "1d_params": "SGD", "embed_params": "SGD"}
    optimizer = get_muon_like_sgdm_optimizer(
        model, muon_lr=lr, adam_lr=adam_lr, weight_decay=0.1, betas=(0.0, 1), muon_momentum=0.0, config=config, verbose=True
    )


trainer = StandardTrainer(
    model,
    optimizer,
    None,
    project_name="Nexus-Nexus",
    run_name=f"{model_size}-{optimizer_name}-LR{lr}-AdamLR{adam_lr}-BS{effective_batch_size}-Steps{total_training_steps}-WSD-River-Start{initial_step}",
    base_ckpt_dir="/your_data_path/user/checkpoints",
)
if optimizer_name in ["Muon", "MuonLikeSGDM", "SGD", "SGDM", "SGDMButEmbedAdam"]:
    scheduler = WSD(optimizer, warmup_steps=0, decay_start_steps=non_decay_training_step, total_training_steps=total_training_steps)
else:
    scheduler = WSD(optimizer, warmup_steps=1000, decay_start_steps=non_decay_training_step, total_training_steps=total_training_steps)
trainer.scheduler = scheduler
if initial_step > 1:
    trainer.optimizer.load_state_dict(torch.load(os.path.join(ckpt_dir, f"step_{initial_step}", "optimizer.pt"), map_location="cpu"))
    print(f"Optimizer Loaded step {initial_step}")

# Step 4: Training
num_gpus = torch.distributed.get_world_size()
print(f"num GPUS: ", num_gpus)
print("=" * 20)


trainer.train(
    train_loader,
    test_loader,
    gradient_accumulation_steps=effective_batch_size // batch_size // num_gpus,
    eval_freq=eval_freq,
    initial_step=initial_step + 1 if initial_step > 1 else initial_step,
    num_training_steps=total_training_steps,
    save_optimizer_state=True,
)
