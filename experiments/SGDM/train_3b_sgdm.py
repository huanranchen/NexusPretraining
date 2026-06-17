import torch
import os
from transformers import AutoTokenizer, Qwen2ForCausalLM, Qwen2Config
from data import collate_fn_just_input_ids, get_nvidia_nemotroncc_combined_dataset
from trainers import StandardTrainer
from optimizers.Muon.MuonLikeSGDM import get_muon_like_sgdm_optimizer
from optimizers import WSD
from torch.utils.data import DataLoader

os.environ["TOKENIZERS_PARALLELISM"] = "false"

"""
MASTER_ADDR=${ARNOLD_WORKER_0_HOST}
MASTER_PORT=(${ARNOLD_WORKER_0_PORT//,/ })
NPROC_PER_NODE=${ARNOLD_WORKER_GPU}
NNODES=${ARNOLD_WORKER_NUM}
NODE_RANK=${ARNOLD_ID}


NCCL_DEBUG=WARN accelerate launch \
  --multi_gpu \
  --num_machines 4 \
  --num_processes 32 \
  --machine_rank ${NODE_RANK} \
  --main_process_ip ${MASTER_ADDR} \
  --main_process_port ${MASTER_PORT} \
  --mixed_precision 'bf16' \
  train_3b.py --math_ratio=40
"""


tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B", trust_remote_code=True)
initial_step: int = 1
ckpt_dir: str = "/your_data_path/checkpoints/Nexus-OLMo-3B/"
# Step 1. Defining Model
config = Qwen2Config.from_pretrained("Qwen/Qwen2.5-3B")
if initial_step > 1:
    model = Qwen2ForCausalLM.from_pretrained(os.path.join(ckpt_dir, f"step_{initial_step}"), torch_dtype=torch.float32, device_map="cpu")
    print(f"Model CKPT Loaded step {initial_step}")
else:
    model = Qwen2ForCausalLM._from_config(config, torch_dtype=torch.float32)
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
effective_batch_size = 256  # 256 * 4k = 1M tokens/batch
batch_size = 1
train_loader = DataLoader(train_set, batch_size=batch_size, collate_fn=collate_fn_just_input_ids, num_workers=2)
test_loader = DataLoader(test_set, batch_size=batch_size, collate_fn=collate_fn_just_input_ids, num_workers=2)

# Step 3: Defining Training Hyperparameters
chinchila_budget = 2
non_decay_training_step = 50000 * chinchila_budget  # Per Chinchila: 2.34B(2.5) size * 20 Chichinla  = 50B tokens,  50B/1M = 50 000 steps
decay_step = 10000
total_training_steps = non_decay_training_step + decay_step
lr = 1e-3
muon_lr, adam_lr = 1e-3, 1e-3
optimizer = get_muon_like_sgdm_optimizer(model, muon_lr=muon_lr, adam_lr=adam_lr, weight_decay=0.1, betas=(0.8, 0.98), verbose=True)
trainer = StandardTrainer(model, optimizer, None, project_name="Nexus-OLMo-3B", run_name=f"D8CT-SGDM{lr}-WSD-{chinchila_budget}xChinchila")
scheduler = WSD(optimizer, warmup_steps=1000, decay_start_steps=non_decay_training_step, total_training_steps=total_training_steps)
# scheduler = CosineScheduler(optimizer, warmup_steps=1000, peak_lr=lr, total_training_steps=total_training_steps)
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
    gradient_accumulation_steps=effective_batch_size / batch_size / num_gpus,
    eval_freq=1000,
    initial_step=1 if initial_step == 1 else initial_step + 1,
    num_training_steps=total_training_steps,
    save_optimizer_state=True,
)
