import torch
import os
import wandb
import time
from accelerate import Accelerator
from tqdm import tqdm
from typing import Callable, Dict
from torch.utils.data import DataLoader
from .criterions import NTPLoss
from utils import model_norm, optimizer_norm, large_model_similarity_gram, large_model_similarity_sequential
from transformers import PreTrainedModel
from bitsandbytes.optim import AdamW8bit
from optimizers import MuonWithAuxAdam

# Future: Configure the compilation backend, maybe more efficient
# from accelerate.utils import TorchDynamoPlugin
# dynamo_plugin = TorchDynamoPlugin(
#     backend="inductor",  # Options: "inductor", "aot_eager", "aot_nvfuser", etc.
#     mode="default",      # Options: "default", "reduce-overhead", "max-autotune"
#     fullgraph=False,
#     dynamic=False
# )
# self.accelerator = Accelerator(dynamo_plugin=dynamo_plugin)

__all__ = ["StandardTrainer"]


class StandardTrainer:
    def __init__(
        self,
        model: PreTrainedModel,
        optimizer: torch.optim.Optimizer,
        scheduler: Callable,
        criterion: Callable = NTPLoss(),
        project_name: str = "pretrain",
        run_name: str = "debug",
        accelerator_config: dict = {},
        base_ckpt_dir: str = "/your_data_path/checkpoints",
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.accelerator = Accelerator(**accelerator_config)
        self.checkpoint_dir = os.path.join(base_ckpt_dir, project_name, run_name)
        self.main_process = self.accelerator.is_main_process
        if self.main_process:
            wandb_dir = os.path.join(f"/home/tiger/wandb/{project_name}", run_name)
            os.makedirs(wandb_dir, exist_ok=True)
            wandb.init(project=project_name, name=run_name, dir=wandb_dir, settings=wandb.Settings(console="off"))
            os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.gradient_track = []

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
                loss = self.criterion(model(input_ids, return_logits=True).logits, input_ids) / gradient_accumulation_steps
                accelerator.backward(loss)
                this_step_loss += accelerator.reduce(loss, reduction="mean").item()
                # Step 2. Update parameter
                if internal_steps % gradient_accumulation_steps == 0:
                    if -visible_steps % eval_freq < 10 and accelerator.is_main_process:  # 记录10次梯度
                        self.gradient_track.append({name: param.grad.clone().cpu() for name, param in model.named_parameters()})
                    if visible_steps % eval_freq == 0 and accelerator.is_main_process:
                        # 2.1 grad norm, optimizer norm
                        self.track_optimizer_status(visible_steps, model, optimizer)
                        # 2.2 gradient similarity for Stochastic EoS
                        grad_similarities, avg_gradient_similarity = large_model_similarity_sequential(self.gradient_track)
                        print(f"Internal gradient similarity at step {visible_steps}: {avg_gradient_similarity:.4f}\n", grad_similarities)
                        self.gradient_track.clear()
                        self.wandb_log({"meta/10_update_grad_similarity": avg_gradient_similarity}, visible_steps)
                    self.perform_optimizer_step(optimizer, scheduler)
                # Step 3. Logging
                num_tokens += input_ids.numel()
                total_tokens = accelerator.reduce(num_tokens, reduction="sum").item()
                if visible_steps % logging_freq == 0 and internal_steps % gradient_accumulation_steps == 0 and accelerator.is_main_process:
                    self.log_status(visible_steps, internal_steps, epoch, this_step_loss, total_tokens, scheduler, progress_bar)
                # Step 4. Evaluation
                if visible_steps % eval_freq == 0 and internal_steps % gradient_accumulation_steps == 0:
                    self.eval(visible_steps, eval_loader, model, save_optimizer_state)
                    model.train()
                # Final: Counter and Progress Bar
                if internal_steps % gradient_accumulation_steps == 0:
                    if call_back is not None:
                        call_back(self, visible_steps)
                    this_step_loss = 0
                    visible_steps += 1
                    if accelerator.is_main_process:
                        progress_bar.update(1)
                    if visible_steps > num_training_steps:
                        break
                internal_steps += 1
            epoch += 1
        # Finish training
        if accelerator.is_main_process:
            wandb.finish()
        accelerator.wait_for_everyone()

    def perform_optimizer_step(self, ddp_optimizer, ddp_scheduler):
        self.accelerator.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        ddp_optimizer.step()
        ddp_scheduler.step()
        ddp_optimizer.zero_grad()

    def log_status(self, visible_steps, internal_steps, epoch, this_step_loss, total_tokens, scheduler, progress_bar):
        self.wandb_log(
            {
                "train/loss": this_step_loss,
                "train/lr": self.optimizer.param_groups[0]["lr"],
                "train/num_tokens": total_tokens,
                "train/epoch": epoch,
                "train/weight_decay": self.optimizer.param_groups[0]["weight_decay"],
            },
            visible_steps,
        )
        progress_bar.set_postfix(
            loss=f"{this_step_loss:.4f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}, steps={visible_steps}",
            visible_steps=visible_steps,
            internal_steps=internal_steps,
        )

    @torch.no_grad()
    def track_optimizer_status(self, steps, ddp_model, optimizer):
        # T1: track gradient norm
        gradient_norms = model_norm(ddp_model, param_type="gradient")
        self.wandb_log(
            {
                "optimizer/grad_l2": gradient_norms["l2"],
                "optimizer/grad_linf": gradient_norms["linf"],
                "optimizer/grad_abs_avg": gradient_norms["abs_avg"],
                "optimizer/grad_rms_norm": gradient_norms["rms_norm"],
            },
            steps,
        )
        # T2: track momentum norm
        if isinstance(optimizer.optimizer, AdamW8bit):
            param_type = "state1"
        elif isinstance(optimizer.optimizer, MuonWithAuxAdam):
            param_type = "momentum_buffer"
        else:
            param_type = "exp_avg"
        optimizer_norms = optimizer_norm(optimizer, param_type=param_type)
        self.wandb_log({"optimizer/momentum_l2": optimizer_norms["l2"], "optimizer/momentum_rms_norm": optimizer_norms["rms_norm"]}, steps)
        # T3: track second order momentum norm
        if isinstance(optimizer.optimizer, MuonWithAuxAdam):
            l1 = l2 = abs_avg = rms_norm = 0
        else:
            param_type = "state2" if isinstance(optimizer.optimizer, AdamW8bit) else "exp_avg_sq"
            optimizer_norms = optimizer_norm(optimizer, param_type=param_type)
            l2, rms_norm, abs_avg = optimizer_norms["l2"], optimizer_norms["rms_norm"], optimizer_norms["abs_avg"]
        self.wandb_log(
            {"optimizer/second_momentum_l2": l2, "optimizer/second_momentum_abs_avg": abs_avg, "optimizer/second_momentum_rms_norm": rms_norm}, steps
        )

    @torch.no_grad()
    def eval(
        self,
        steps: int,
        eval_loader: DataLoader = None,
        ddp_model: PreTrainedModel = None,
        save_optimizer_state: bool = False,
        num_gradient_similarity_test_batch: int = 10,
    ):
        # E1: eval loss
        start_time = time.time()
        ddp_model.train()
        if eval_loader is not None:
            eval_loss, gradients = self.eval_loss(eval_loader, ddp_model, num_gradient_similarity_test_batch)
            if self.accelerator.is_main_process:
                self.wandb_log({"eval/eval_loss": eval_loss}, steps)
                print("Eval loss at step: {} evaluated in {} seconds".format(steps, time.time() - start_time))
        if self.accelerator.is_main_process:
            # E2: weight norm
            model_norms = model_norm(ddp_model)
            self.wandb_log(
                {
                    "norm/l1": model_norms["l1"],
                    "norm/l2": model_norms["l2"],
                    "norm/abs_avg": model_norms["abs_avg"],
                    "norm/basin_distance": model_norms["basin_distance"],
                    "norm/linf": model_norms["linf"],
                    "norm/rms_norm": model_norms["rms_norm"],
                },
                steps,
            )
            print("Model norm at step: {} evaluated in {} seconds".format(steps, time.time() - start_time))
            # E3: Gradient Similarity
            if eval_loader is not None:
                _, grad_similarity, per_param_grad_similarities, per_param_grad_similarities_avg = large_model_similarity_gram(gradients)
                self.wandb_log(
                    {"meta/grad_similarity": grad_similarity, "meta/param_wise_grad_similarity_avg": per_param_grad_similarities_avg}, steps
                )
                per_param_grad_similarities = {
                    f"meta/param_wise_grad_similarity/{name}": value for name, value in per_param_grad_similarities.items()
                }
                self.wandb_log(per_param_grad_similarities, steps)
                print("Gradient similarity at step: {} evaluated in {} seconds".format(steps, time.time() - start_time))
            # E4: Hessian
            # F: Saving and recover
            self.save_checkpoint_and_states(steps, save_optimizer_state)
            print("Checkpoint at step: {} handled in {} seconds".format(steps, time.time() - start_time))
        self.accelerator.wait_for_everyone()
        ddp_model.train()

    @torch.no_grad()
    def eval_loss(
        self,
        eval_loader: DataLoader,
        ddp_model: PreTrainedModel,
        num_gradient_similarity_test_batch: int = 10,
    ):
        ddp_eval_loader = self.accelerator.prepare(eval_loader)
        eval_loss, count, gradients = 0, 0, []
        pbar = tqdm(ddp_eval_loader) if self.accelerator.is_main_process else ddp_eval_loader
        for i, input_ids in enumerate(pbar):
            if i >= num_gradient_similarity_test_batch:
                loss = self.criterion(ddp_model(input_ids, return_logits=True).logits, input_ids)
            else:
                with torch.enable_grad():
                    loss = self.criterion(ddp_model(input_ids, return_logits=True).logits, input_ids)
                    self.accelerator.backward(loss)
                    if self.accelerator.is_main_process:
                        gradients.append({name: p.grad.cpu() for name, p in ddp_model.named_parameters()})
                    ddp_model.zero_grad()
                torch.cuda.empty_cache()
            eval_loss += self.accelerator.reduce(loss, reduction="mean").item()
            count += 1
        eval_loss /= count
        return eval_loss, gradients

    @staticmethod
    def exponential_saving_function(ckpt_step: int) -> bool:
        if ckpt_step < 10:
            return False
        if ckpt_step < 10000:
            return int(str(ckpt_step)[1:]) == 0  # 只eval 200 400 600 800 1000 2000 3000 ....
        if 10000 <= ckpt_step <= 100000:
            return int(str(ckpt_step)[2:]) == 0
        return int(str(ckpt_step)[3:]) == 0

    def save_checkpoint_and_states(self, steps: int, save_optimizer_state: bool = False, exponential_saving: bool = True):
        if self.accelerator.is_main_process and (not exponential_saving or self.exponential_saving_function(steps)):
            ckpt_path = os.path.join(self.checkpoint_dir, f"step_{steps}/")
            os.makedirs(ckpt_path, exist_ok=True)
            self.model.save_pretrained(ckpt_path)
            if save_optimizer_state:
                torch.save(self.optimizer.state_dict(), os.path.join(ckpt_path, "optimizer.pt"))

    def wandb_log(self, log_dict: Dict[str, float], step: int):
        if self.main_process:
            log_dict["train_step"] = step
            wandb.log(log_dict, step=step)
