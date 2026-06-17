import torch
import os
import argparse
from transformers import AutoTokenizer, Qwen2ForCausalLM, Qwen2Config
from data import collate_fn_just_input_ids, get_nvidia_nemotroncc_combined_dataset
from trainers import NexusInnerSGDPrecisionTrainer
from torch.utils.data import DataLoader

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
  train_3b_sgdm_nexus.py
  
NCCL_DEBUG=WARN accelerate launch --mixed_precision=bf16 --main_process_port 12305 train_3b_sgdm_nexus.py  
"""


os.environ["TOKENIZERS_PARALLELISM"] = "false"

parser = argparse.ArgumentParser()
parser.add_argument("--inner_lr", type=float, default=0.01)
parser.add_argument("--cwa_batch_size", type=int, default=128)
args = parser.parse_args()
inner_lr, cwa_batch_size = args.inner_lr, args.cwa_batch_size
print("cwa config: inner_lr: {}".format(inner_lr, cwa_batch_size))


tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)
initial_step: int = 1
# Step 1. Defining Model
config = Qwen2Config.from_pretrained("Qwen/Qwen2.5-3B")
if initial_step > 1:
    model = Qwen2ForCausalLM.from_pretrained(
        os.path.join(f"/your_data_path/checkpoints/Nexus-OLMo-3B/", f"step_{initial_step}"),
        torch_dtype=torch.float32,
        device_map="cpu",
    )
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
# whole_set = get_olmo2_data_kaiyue_mixture_from_tokenized(budget=1000)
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
outer_lr = 1e-3

trainer = NexusInnerSGDPrecisionTrainer(
    model,
    inner_lr,
    outer_lr,
    project_name="Nexus-OLMo-3B",
    run_name=f"SGDM-Cosine-0xCWA-CWABS{cwa_batch_size}-LR{outer_lr}-InnerNSGDLR{inner_lr}",
    mode="cosine",
    outer_optimizer_type="MuonLikeSGDM",
    total_training_steps=total_training_steps,
    decay_start_steps=non_decay_training_step,
    scheduler_type="WSD",
)

if initial_step > 1:
    trainer.outer_optimizer.load_state_dict(
        torch.load(os.path.join(trainer.checkpoint_dir, f"step_{initial_step}", "optimizer.pt"), map_location="cpu")
    )
    print(f"Optimizer Loaded step {initial_step}")

# Step 4: Training
num_gpus = torch.distributed.get_world_size()
print(f"num GPUS: ", num_gpus)
print("=" * 20)
trainer.train(
    train_loader,
    test_loader,
    gradient_accumulation_steps=effective_batch_size // batch_size // num_gpus,
    eval_freq=1000,
    initial_step=1 if initial_step == 1 else initial_step + 1,
    save_optimizer_state=True,
    cwa_inner_accumulation_steps=cwa_batch_size // batch_size // num_gpus,
)
