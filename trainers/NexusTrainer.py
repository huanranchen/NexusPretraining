import torch
import wandb
import copy
from tqdm import tqdm
from typing import Callable
from torch.utils.data import DataLoader
from transformers import PreTrainedModel
from .StandardTrainer import StandardTrainer
from .criterions import NTPLoss
from bitsandbytes.optim import AdamW8bit
from optimizers import WSD, CosineScheduler, SGD, AdamW, get_muon_optimizer, get_muon_like_sgdm_optimizer
from utils import large_model_similarity_sequential

__all__ = ["NexusTrainer", "NexusInnerSGDPrecisionTrainer"]


"""
We provide two implementations of Nexus Algorithm.

NexusTrainer is more intuitive and closer to the pseudo code in the paper. However, when inner_lr->0, it has some numerical issues, and do not converge to baseline.

NexusInnerSGDPrecisionTrainer is more stable and converges to baseline when inner_lr->0.

"""


def move_optimizer_states(optimizer, device):
    for param, state in optimizer.state.items():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)


class NexusTrainer(StandardTrainer):
    def __init__(
        self,
        model: PreTrainedModel,
        inner_lr: float = 0.4,
        outer_lr: float = 2e-3,
        criterion: Callable = NTPLoss(),
        inner_optimizer_type: str = "SGD",
        outer_optimizer_type: str = "AdamW",
        project_name: str = "pretrain",
        run_name: str = "debug",
        mode: str = "cosine",
        scheduler_type: str = "WSD",
        cwa_weight: float = 0.0,
        warmup_steps: int = 1000,
        total_training_steps: int = 50000,
        decay_start_steps: int = 40000,
        accelerator_config: dict = {},
        normalize_gradient_epsilon: float = 1e-8,
        offload_outer_model: bool = False,
        inner_fp64: bool = False,
    ) -> None:
        assert outer_optimizer_type in ["AdamW", "AdamW8bit", "Muon"], f"outer_optimizer_type {outer_optimizer_type} not supported"
        assert scheduler_type in ["WSD", "cosine"], f"scheduler_type {scheduler_type} not supported"
        self.inner_lr, self.outer_lr = inner_lr, outer_lr
        inner_model, outer_model = copy.deepcopy(model), model
        if inner_fp64:
            inner_model = inner_model.to(torch.float64)
        # ---------------------------------------- inner optimizers ----------------------------------------
        if inner_optimizer_type == "SGD":
            inner_optimizer = SGD(inner_model.parameters(), lr=self.inner_lr, momentum=0.0)
        elif inner_optimizer_type == "AdamW":
            inner_optimizer = AdamW(inner_model.parameters(), lr=self.inner_lr, weight_decay=0.2, betas=(0.9, 0.95), eps=1e-10)
        elif inner_optimizer_type in ["Muon", "NMuon"]:
            inner_optimizer = get_muon_optimizer(
                inner_model,
                muon_lr=self.inner_lr,
                adam_lr=self.inner_lr,
                weight_decay=0.0,
                betas=(0.0, 0.0),
                muon_momentum=0,
                optimizer_name=inner_optimizer_type,
            )
        # ---------------------------------------- outer optimizers ----------------------------------------
        if outer_optimizer_type == "AdamW":
            outer_optimizer = AdamW(outer_model.parameters(), lr=self.outer_lr, weight_decay=0.2, betas=(0.9, 0.95), eps=1e-10)
        elif outer_optimizer_type == "AdamW8bit":
            outer_optimizer = AdamW8bit(outer_model.parameters(), lr=self.outer_lr, weight_decay=0.2, betas=(0.9, 0.95), eps=1e-10)
        elif outer_optimizer_type == "Muon":
            outer_optimizer = get_muon_optimizer(outer_model, muon_lr=self.outer_lr, adam_lr=1e-3, weight_decay=0.1, betas=(0.8, 0.98))
        self.inner_optimizer, self.outer_optimizer = inner_optimizer, outer_optimizer
        self.inner_model, self.outer_model = inner_model, outer_model
        super().__init__(model, self.outer_optimizer, None, criterion, project_name, run_name, accelerator_config)
        if scheduler_type == "WSD":
            self.scheduler = WSD(
                outer_optimizer, warmup_steps=warmup_steps, decay_start_steps=decay_start_steps, total_training_steps=total_training_steps
            )
        elif scheduler_type == "cosine":
            self.scheduler = CosineScheduler(outer_optimizer, warmup_steps=warmup_steps, peak_lr=outer_lr, total_training_steps=total_training_steps)
        self.cwa_inner_gradient_track = []
        assert mode in ["dot", "cosine"], f"mode {mode} not supported"
        self.mode = mode
        self.cwa_weight = cwa_weight
        self.total_training_steps = total_training_steps
        self.normalize_gradient_epsilon = normalize_gradient_epsilon
        assert not (offload_outer_model and cwa_weight > 0.0), "Cannot offload outer model with cwa_weight > 0.0"
        self.offload_outer_model = offload_outer_model

    def train(
        self,
        train_loader: DataLoader,
        eval_loader: DataLoader = None,
        gradient_accumulation_steps: int = 1,
        cwa_inner_accumulation_steps: int = 1,
        logging_freq: int = 10,
        eval_freq: int = 100,
        initial_step: int = 1,
        save_optimizer_state: bool = False,
    ):
        assert (
            gradient_accumulation_steps % cwa_inner_accumulation_steps == 0
        ), f"gradient_accumulation_steps {gradient_accumulation_steps} must be divisible by cwa_inner_accumulation_steps {cwa_inner_accumulation_steps}"
        accelerator = self.accelerator
        self.scheduler.last_epoch = initial_step * torch.distributed.get_world_size()
        inner_model, outer_model, train_loader, scheduler = accelerator.prepare(self.inner_model, self.outer_model, train_loader, self.scheduler)
        # ---------------------------------------- offload outer model ----------------------------------------
        inner_optimizer, outer_optimizer = accelerator.prepare(self.inner_optimizer, self.outer_optimizer)
        if self.offload_outer_model:
            outer_model.to("cpu")
            move_optimizer_states(outer_optimizer, "cpu")
        internal_steps, visible_steps, epoch, this_step_loss = 1, 1, 1, 0.0
        num_tokens = torch.tensor([0], device=accelerator.device, dtype=torch.int64)
        if accelerator.is_main_process:
            progress_bar = tqdm(total=self.total_training_steps, desc="Training Steps")
        while visible_steps <= self.total_training_steps:
            inner_model.train()
            outer_model.train()
            for input_ids in train_loader:
                # Preparation: Rolling data
                if visible_steps < initial_step:
                    if internal_steps % gradient_accumulation_steps == 0:
                        visible_steps += 1
                        if accelerator.is_main_process:
                            progress_bar.update(1)
                    internal_steps += 1
                    continue
                # Step 1. Forward and Backward
                loss = self.criterion(inner_model(input_ids, return_logits=True).logits, input_ids) / gradient_accumulation_steps
                accelerator.backward(loss)
                this_step_loss += accelerator.reduce(loss, reduction="mean").item()
                # Step 1.2 求period model的梯度
                if self.cwa_weight != 0.0:
                    print("CWA Model Backward")
                    period_loss = self.criterion(outer_model(input_ids, return_logits=True).logits, input_ids) / gradient_accumulation_steps
                    accelerator.backward(period_loss)
                # Step 2. Update parameter
                if internal_steps % cwa_inner_accumulation_steps == 0:
                    # Step 4.1 CWA Eval: Inner loop update gradient similarity
                    if visible_steps % eval_freq == 0 and accelerator.is_main_process:
                        self.cwa_inner_gradient_track.append({name: param.grad.clone().cpu() for name, param in inner_model.named_parameters()})
                        if internal_steps % gradient_accumulation_steps == 0:
                            grad_similarities, avg_gradient_similarity = large_model_similarity_sequential(self.cwa_inner_gradient_track)
                            print(f"Internal gradient similarity at step {visible_steps}: {avg_gradient_similarity:.4f}")
                            print(grad_similarities)
                            self.cwa_inner_gradient_track.clear()
                            wandb.log({"meta/inner_loop_update_grad_similarity": avg_gradient_similarity}, step=visible_steps)
                    # Update Inner
                    if self.mode == "cosine":
                        self.normalize_gradient(inner_model)
                    inner_optimizer.step()
                    inner_optimizer.zero_grad()
                    # Outer Model Grad Processing
                    if self.cwa_weight != 0.0:
                        self.normalize_gradient(outer_model)
                        for param in outer_model.parameters():
                            if getattr(param, "first_order_grad", None) is None:
                                param.first_order_grad = param.grad.clone()
                            else:
                                param.first_order_grad.add_(param.grad)
                        outer_model.zero_grad()
                if internal_steps % gradient_accumulation_steps == 0:
                    # ---------------------------------------- offload outer model ----------------------------------------
                    if self.offload_outer_model:
                        outer_model.to(accelerator.device)
                        move_optimizer_states(outer_optimizer, accelerator.device)
                    # 2.1 计算梯度
                    for inner_model_param, outer_model_param in zip(inner_model.parameters(), outer_model.parameters()):
                        loss_grad = outer_model_param.first_order_grad if self.cwa_weight != 0.0 else 0
                        all_grad = inner_model_param.data - outer_model_param.data + self.cwa_weight * self.inner_lr * loss_grad
                        outer_model_param.grad = (-all_grad / self.inner_lr).to(torch.float32)
                    if visible_steps % eval_freq == 0 and accelerator.is_main_process:
                        self.track_optimizer_status(visible_steps, outer_model, outer_optimizer)
                    # 2.1.2 gradient clipping
                    accelerator.clip_grad_norm_(outer_model.parameters(), max_norm=1.0)
                    # 2.2 update
                    outer_optimizer.step()
                    scheduler.step()
                    # 2.3 clear grad, 重置period
                    inner_model.zero_grad()
                    outer_model.zero_grad()
                    if self.cwa_weight != 0.0:
                        for param in outer_model.parameters():
                            param.first_order_grad = None
                    # 2.4 copy outer model to inner model
                    for inner_model_param, outer_model_param in zip(inner_model.parameters(), outer_model.parameters()):
                        inner_model_param.data = outer_model_param.data.to(inner_model_param.data.dtype).clone()
                num_tokens += input_ids.numel()
                total_tokens = accelerator.reduce(num_tokens, reduction="sum").item()
                # Step 3. Logging
                if visible_steps % logging_freq == 0 and internal_steps % gradient_accumulation_steps == 0 and self.accelerator.is_main_process:
                    self.log_status(visible_steps, internal_steps, epoch, this_step_loss, total_tokens, scheduler, progress_bar)
                # Step 4. Evaluation
                if visible_steps % eval_freq == 0 and internal_steps % gradient_accumulation_steps == 0:
                    # 4.2 eval
                    outer_model.eval()
                    self.eval(visible_steps, eval_loader, outer_model, save_optimizer_state)
                    outer_model.train()
                # Final: Counter and Progress Bar
                if internal_steps % gradient_accumulation_steps == 0:
                    # ---------------------------------------- offload outer model ----------------------------------------
                    if self.offload_outer_model:
                        outer_model.to("cpu")
                        move_optimizer_states(outer_optimizer, "cpu")
                    this_step_loss = 0
                    visible_steps += 1
                    if accelerator.is_main_process:
                        progress_bar.update(1)
                    if visible_steps > self.total_training_steps:
                        break
                internal_steps += 1
            epoch += 1

    def normalize_gradient(self, model):
        for param in model.parameters():
            if param.grad is not None:
                param.grad = param.grad / (torch.norm(param.grad) + self.normalize_gradient_epsilon)


class NexusInnerSGDPrecisionTrainer(StandardTrainer):
    def __init__(
        self,
        model: PreTrainedModel,
        inner_lr: float = 0.4,
        outer_lr: float = 2e-3,
        criterion: Callable = NTPLoss(),
        outer_optimizer_type: str = "AdamW",
        project_name: str = "pretrain",
        run_name: str = "debug",
        mode: str = "cosine",
        scheduler_type: str = "WSD",
        warmup_steps: int = 1000,
        total_training_steps: int = 50000,
        decay_start_steps: int = 40000,
        accelerator_config: dict = {},
        normalize_gradient_epsilon: float = 1e-8,
    ) -> None:
        assert outer_optimizer_type in ["AdamW", "AdamW8bit", "Muon", "MuonLikeSGDM"], f"outer_optimizer_type {outer_optimizer_type} not supported"
        assert scheduler_type in ["WSD", "cosine"], f"scheduler_type {scheduler_type} not supported"
        self.inner_lr, self.outer_lr = inner_lr, outer_lr
        # ---------------------------------------- inner optimizers ----------------------------------------
        inner_optimizer = SGD(model.parameters(), lr=self.inner_lr, momentum=0.0)
        # ---------------------------------------- outer optimizers ----------------------------------------
        if outer_optimizer_type == "AdamW":
            outer_optimizer = AdamW(model.parameters(), lr=self.outer_lr, weight_decay=0.2, betas=(0.9, 0.95), eps=1e-10)
        elif outer_optimizer_type == "AdamW8bit":
            outer_optimizer = AdamW8bit(model.parameters(), lr=self.outer_lr, weight_decay=0.2, betas=(0.9, 0.95), eps=1e-10)
        elif outer_optimizer_type == "Muon":
            outer_optimizer = get_muon_optimizer(model, muon_lr=self.outer_lr, adam_lr=1e-3, weight_decay=0.1, betas=(0.8, 0.98))
        elif outer_optimizer_type == "MuonLikeSGDM":
            outer_optimizer = get_muon_like_sgdm_optimizer(model, muon_lr=self.outer_lr, adam_lr=1e-3, weight_decay=0.1, betas=(0.8, 0.98))
        self.inner_optimizer, self.outer_optimizer = inner_optimizer, outer_optimizer
        self.model = model
        super().__init__(model, self.outer_optimizer, None, criterion, project_name, run_name, accelerator_config)
        if scheduler_type == "WSD":
            self.scheduler = WSD(
                outer_optimizer, warmup_steps=warmup_steps, decay_start_steps=decay_start_steps, total_training_steps=total_training_steps
            )
        elif scheduler_type == "cosine":
            self.scheduler = CosineScheduler(outer_optimizer, warmup_steps=warmup_steps, peak_lr=outer_lr, total_training_steps=total_training_steps)
        self.cwa_inner_gradient_track = []
        assert mode in ["dot", "cosine"], f"mode {mode} not supported"
        self.mode = mode
        self.total_training_steps = total_training_steps
        self.normalize_gradient_epsilon = normalize_gradient_epsilon

    def train(
        self,
        train_loader: DataLoader,
        eval_loader: DataLoader = None,
        gradient_accumulation_steps: int = 1,
        cwa_inner_accumulation_steps: int = 1,
        logging_freq: int = 10,
        eval_freq: int = 100,
        initial_step: int = 1,
        save_optimizer_state: bool = False,
    ):
        assert (
            gradient_accumulation_steps % cwa_inner_accumulation_steps == 0
        ), f"gradient_accumulation_steps {gradient_accumulation_steps} must be divisible by cwa_inner_accumulation_steps {cwa_inner_accumulation_steps}"
        accelerator = self.accelerator
        self.scheduler.last_epoch = initial_step * torch.distributed.get_world_size()
        model, train_loader, scheduler = accelerator.prepare(self.model, train_loader, self.scheduler)
        inner_optimizer, outer_optimizer = accelerator.prepare(self.inner_optimizer, self.outer_optimizer)
        internal_steps, visible_steps, epoch, this_step_loss = 1, 1, 1, 0.0
        num_tokens = torch.tensor([0], device=accelerator.device, dtype=torch.int64)
        if accelerator.is_main_process:
            progress_bar = tqdm(total=self.total_training_steps, desc="Training Steps")
        while visible_steps <= self.total_training_steps:
            model.train()
            update = {name: torch.zeros_like(param, requires_grad=False) for name, param in model.named_parameters()}
            for input_ids in train_loader:
                # Preparation: Rolling data
                if visible_steps < initial_step:
                    if internal_steps % gradient_accumulation_steps == 0:
                        visible_steps += 1
                        if accelerator.is_main_process:
                            progress_bar.update(1)
                    internal_steps += 1
                    continue
                # Step 1. Forward and Backward
                loss = self.criterion(model(input_ids, return_logits=True).logits, input_ids) / gradient_accumulation_steps
                accelerator.backward(loss)
                this_step_loss += accelerator.reduce(loss, reduction="mean").item()
                # Step 2. Update parameter
                if internal_steps % cwa_inner_accumulation_steps == 0:
                    # Step 4.1 CWA Eval: Inner loop update gradient similarity
                    if visible_steps % eval_freq == 0 and accelerator.is_main_process:
                        self.cwa_inner_gradient_track.append({name: param.grad.clone().cpu() for name, param in model.named_parameters()})
                        if internal_steps % gradient_accumulation_steps == 0:
                            grad_similarities, avg_gradient_similarity = large_model_similarity_sequential(self.cwa_inner_gradient_track)
                            print(f"Internal gradient similarity at step {visible_steps}: {avg_gradient_similarity:.4f}")
                            print(grad_similarities)
                            self.cwa_inner_gradient_track.clear()
                            wandb.log({"meta/inner_loop_update_grad_similarity": avg_gradient_similarity}, step=visible_steps)
                    # Update Inner
                    if self.mode == "cosine":
                        self.normalize_gradient(model)
                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            update[name] += -self.inner_lr * param.grad
                    inner_optimizer.step()
                    inner_optimizer.zero_grad()
                if internal_steps % gradient_accumulation_steps == 0:
                    # 2.1.1 roll back and assign gradient
                    with torch.no_grad():
                        for name, param in model.named_parameters():
                            if param.requires_grad:
                                param.add_(-update[name])
                                param.grad = -update[name] / self.inner_lr
                    if visible_steps % eval_freq == 0 and accelerator.is_main_process:
                        self.track_optimizer_status(visible_steps, model, outer_optimizer)
                    # 2.1.2 gradient clipping
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    # 2.2 update
                    outer_optimizer.step()
                    scheduler.step()
                    # 2.3 clear grad, 重置period
                    model.zero_grad()
                    for name in update:
                        update[name].zero_()
                num_tokens += input_ids.numel()
                total_tokens = accelerator.reduce(num_tokens, reduction="sum").item()
                # Step 3. Logging
                if visible_steps % logging_freq == 0 and internal_steps % gradient_accumulation_steps == 0 and self.accelerator.is_main_process:
                    self.log_status(visible_steps, internal_steps, epoch, this_step_loss, total_tokens, scheduler, progress_bar)
                # Step 4. Evaluation
                if visible_steps % eval_freq == 0 and internal_steps % gradient_accumulation_steps == 0:
                    # 4.2 eval
                    model.eval()
                    self.eval(visible_steps, eval_loader, model, save_optimizer_state)
                    model.train()
                # Final: Counter and Progress Bar
                if internal_steps % gradient_accumulation_steps == 0:
                    this_step_loss = 0
                    visible_steps += 1
                    if accelerator.is_main_process:
                        progress_bar.update(1)
                    if visible_steps > self.total_training_steps:
                        break
                internal_steps += 1
            epoch += 1

    def normalize_gradient(self, model):
        for name, param in model.named_parameters():
            if param.grad is not None:
                param.grad = param.grad / (torch.norm(param.grad) + self.normalize_gradient_epsilon)
