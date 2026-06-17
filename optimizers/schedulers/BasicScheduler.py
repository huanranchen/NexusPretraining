import torch
import math
from torch.optim.lr_scheduler import LRScheduler, StepLR


__all__ = ["ConstantLR", "WarmupConstantScheduler", "WSD", "LinearScheduler", "CosineScheduler"]


class ConstantLR(LRScheduler):
    def __init__(self, optimizer, last_epoch=-1):
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return self.base_lrs


class WarmupConstantScheduler(LRScheduler):
    def __init__(self, optimizer, warmup_steps: int = 2000, last_epoch=-1):
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        real_current_step = self.last_epoch // torch.distributed.get_world_size()
        if real_current_step < self.warmup_steps:
            return [base_lr * real_current_step / self.warmup_steps for base_lr in self.base_lrs]
        else:
            return self.base_lrs


class WSD(LRScheduler):
    def __init__(
        self,
        optimizer,
        warmup_steps: int = 2000,
        decay_start_steps: int = 580000,
        total_training_steps: int = 600000,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        self.decay_start_steps = decay_start_steps
        self.total_training_steps = total_training_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        # warning：这个会不会导致cuda_visible_devices 和number used gpus不一致时的问题？
        # warning: 注意这个是在fix accelerator的bug。https://huggingface.co/docs/accelerate/concept_guides/performance#learning-rates
        # https://discuss.huggingface.co/t/learning-rate-scheduler-distributed-training/30453
        # 写新的scheduler的时候务必注意要fix这个bug
        real_current_step = self.last_epoch // torch.distributed.get_world_size()
        # try:
        #     assert type(real_current_step) == int
        # except:
        #     print("========>", self.last_epoch, real_current_step, "<==========")
        if real_current_step < self.warmup_steps:
            return [base_lr * real_current_step / self.warmup_steps for base_lr in self.base_lrs]
        elif self.total_training_steps >= real_current_step > self.decay_start_steps:
            progress = (real_current_step - self.decay_start_steps) / (self.total_training_steps - self.decay_start_steps)
            progress = min(progress, 1.0)
            return [base_lr * (1.0 - progress) for base_lr in self.base_lrs]
        else:
            return self.base_lrs


class LinearScheduler(LRScheduler):
    def __init__(
        self,
        optimizer,
        warmup_steps: int = 2000,
        peak_lr: float = 2.5e-4,
        end_lr: float = 0,
        total_training_steps: int = 100000,
        last_epoch: int = -1,
    ):
        self.peak_lr = peak_lr
        self.end_lr = end_lr
        self.total_training_steps = total_training_steps  # FIXME: total_steps会overwrite accelerator的父类，导致出问题！！
        self.k = (end_lr - peak_lr) / total_training_steps
        self.b = peak_lr
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        # warning：这个会不会导致cuda_visible_devices 和number used gpus不一致时的问题？
        # warning: 注意这个是在fix accelerator的bug。https://huggingface.co/docs/accelerate/concept_guides/performance#learning-rates
        # https://discuss.huggingface.co/t/learning-rate-scheduler-distributed-training/30453
        # 写新的scheduler的时候务必注意要fix这个bug
        real_current_step = self.last_epoch // torch.distributed.get_world_size()
        if real_current_step < self.warmup_steps:
            return [base_lr * real_current_step / self.warmup_steps for base_lr in self.base_lrs]
        return [self.k * real_current_step + self.b for base_lr in self.base_lrs]


class CosineScheduler(LRScheduler):
    def __init__(
        self,
        optimizer,
        warmup_steps: int = 2000,
        peak_lr: float = 2.5e-4,
        end_lr: float = 0,
        total_training_steps: int = 100000,
        last_epoch: int = -1,
    ):
        self.peak_lr = peak_lr
        self.end_lr = end_lr
        self.decay_phase_steps = total_training_steps - warmup_steps
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        # warning：这个会不会导致cuda_visible_devices 和number used gpus不一致时的问题？
        # warning: 注意这个是在fix accelerator的bug。https://huggingface.co/docs/accelerate/concept_guides/performance#learning-rates
        # https://discuss.huggingface.co/t/learning-rate-scheduler-distributed-training/30453
        # 写新的scheduler的时候务必注意要fix这个bug
        real_current_step = self.last_epoch // torch.distributed.get_world_size()
        if real_current_step < self.warmup_steps:
            return [base_lr * real_current_step / self.warmup_steps for base_lr in self.base_lrs]
        progress = (real_current_step - self.warmup_steps) / self.decay_phase_steps
        # print(real_current_step, progress, (self.peak_lr - self.end_lr) / 2 * (1 + math.cos(math.pi * progress)) + self.end_lr)
        return [(self.peak_lr - self.end_lr) / 2 * (1 + math.cos(math.pi * progress)) + self.end_lr for _ in self.base_lrs]
