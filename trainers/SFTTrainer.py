import torch
from transformers import PreTrainedModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import List , Callable
from .StandardTrainer import StandardTrainer


__all__ = ["SFTTrainer"]


class SFTTrainer(StandardTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def train(
        self,
        train_loader: DataLoader,
        eval_loader: DataLoader = None,
        gradient_accumulation_steps: int = 1,
        num_training_steps: int = 600000,
        logging_freq: int = 10,
        eval_freq: int = 100,
        initial_step: int = 1,
        save_optimizer_state: bool = False,
        call_back: Callable = None,
    ):
        accelerator = self.accelerator
        self.scheduler.last_epoch = initial_step * torch.distributed.get_world_size()
        model, optimizer, train_loader, scheduler = accelerator.prepare(self.model, self.optimizer, train_loader, self.scheduler)
        internal_steps, visible_steps, epoch, this_step_loss = 1, 1, 1, 0.0
        num_tokens = torch.tensor([0], device=accelerator.device, dtype=torch.int64)
        if accelerator.is_main_process:
            progress_bar = tqdm(total=num_training_steps, desc="Training Steps")
        while visible_steps <= num_training_steps:
            model.train()
            for input_ids in train_loader:
                # Preparation: Rolling data
                if visible_steps < initial_step:
                    if internal_steps % gradient_accumulation_steps == 0:
                        visible_steps += 1
                        if accelerator.is_main_process:
                            progress_bar.update(1)
                        accelerator.wait_for_everyone()
                    internal_steps += 1
                    continue
                # Step 1. Forward and Backward
                loss = model(**input_ids, return_logits=True).loss / gradient_accumulation_steps
                accelerator.backward(loss)
                this_step_loss += accelerator.reduce(loss, reduction="mean").item()
                # Step 2. Update parameter
                if internal_steps % gradient_accumulation_steps == 0:
                    if visible_steps % eval_freq == 0:
                        self.track_optimizer_status(visible_steps, model, optimizer)
                    accelerator.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                # Step 3. Logging
                num_tokens += input_ids["input_ids"].numel()
                total_tokens = accelerator.reduce(num_tokens, reduction="sum").item()
                if visible_steps % logging_freq == 0 and internal_steps % gradient_accumulation_steps == 0 and self.accelerator.is_main_process:
                    self.log_status(visible_steps, internal_steps, epoch, this_step_loss, total_tokens, scheduler, progress_bar)
                # Step 4. Evaluation
                if visible_steps % eval_freq == 0 and internal_steps % gradient_accumulation_steps == 0:
                    self.eval(visible_steps, eval_loader, model, save_optimizer_state)
                    model.train()
                # Final: Counter and Progress Bar
                if internal_steps % gradient_accumulation_steps == 0:
                    if call_back is not None:
                        call_back(self, visible_steps, ddp_model=model)
                    this_step_loss = 0
                    visible_steps += 1
                    if accelerator.is_main_process:
                        progress_bar.update(1)
                    if visible_steps > num_training_steps:
                        break
                internal_steps += 1
            epoch += 1

    def eval_loss(
        self,
        eval_loader: DataLoader,
        ddp_model: PreTrainedModel,
        num_gradient_similarity_test_batch: int = 10,
    ):
        ddp_eval_loader = self.accelerator.prepare(eval_loader)
        eval_loss, count, gradients = 0, 0, []
        for i, input_ids in enumerate(tqdm(ddp_eval_loader)):
            if i >= num_gradient_similarity_test_batch:
                loss = ddp_model(**input_ids, return_logits=True).loss
            else:
                with torch.enable_grad():
                    loss = ddp_model(**input_ids, return_logits=True).loss
                    self.accelerator.backward(loss)
                    if self.accelerator.is_main_process:
                        gradients.append({name: p.grad.cpu() for name, p in self.model.named_parameters()})
                    ddp_model.zero_grad()
                torch.cuda.empty_cache()
            eval_loss += self.accelerator.reduce(loss, reduction="mean").item()
            count += 1
        eval_loss /= count
        return eval_loss, gradients
