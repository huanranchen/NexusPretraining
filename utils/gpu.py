import torch
import time
import argparse
from accelerate import Accelerator

"""
NCCL_DEBUG=WARN accelerate launch --main_process_port=12306 gpu.py
nohup env NCCL_DEBUG=WARN accelerate launch --main_process_port=12306 gpu.py > ~/nohup.out 2>&1 &
"""


def hold_gpu_low_memory_high_usage():
    model = torch.nn.Linear(3, 3)
    accelerator = Accelerator()
    model = accelerator.prepare(model)
    for _ in range(1000000):
        if accelerator.is_main_process:
            print("Hello, world!")
            time.sleep(100)
        accelerator.wait_for_everyone()


def hold_gpu_one_process():
    a = torch.randn(1, device="cuda")
    while True:
        a.add_(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="low_memory_high_usage")
    args = parser.parse_args()
    if args.mode == "low_memory_high_usage":
        hold_gpu_low_memory_high_usage()
    elif args.mode == "one_process":
        hold_gpu_one_process()
    else:
        raise ValueError(f"Unknown mode: {args.mode}")
