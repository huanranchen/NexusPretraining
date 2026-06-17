import torch
import os
import wandb
import queue
import traceback
import multiprocessing as mp
import time
from accelerate import Accelerator
from tqdm import tqdm
from typing import Callable, Dict
from torch.utils.data import DataLoader
from .criterions import NTPLoss
from .StandardTrainer import StandardTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer


__all__ = ["ConcomitantBenchmarkEvaluator"]


class ConcomitantBenchmarkEvaluator(StandardTrainer):
    def __init__(
        self,
        criterion: Callable = NTPLoss(),
        tokenizer: AutoTokenizer = None,
        project_name: str = "pretrain",
        run_name: str = "debug",
        use_accelerator: bool = True,
        accelerator_config: dict = {},
        base_ckpt_dir: str = "/your_data_path/checkpoints",
    ) -> None:
        self.criterion = criterion
        if use_accelerator:
            self.accelerator = Accelerator(**accelerator_config)
        self.checkpoint_dir = os.path.join(base_ckpt_dir, project_name, run_name)
        if not use_accelerator or self.accelerator.is_main_process:
            wandb_dir = os.path.join(f"/home/tiger/wandb/{project_name}", run_name)
            os.makedirs(wandb_dir, exist_ok=True)
            wandb.init(project=project_name, name="Bench-" + run_name, dir=wandb_dir)
            wandb.define_metric("train_step")
            wandb.define_metric("benchmark/*", step_metric="train_step")
        self.tokenizer = tokenizer  # 用于评估benchmark任务

    def standard_eval_companion(
        self,
        eval_loader: DataLoader = None,
        num_training_steps: int = 600000,
        initial_step: int = 1,
        save_optimizer_state: bool = False,
    ):
        accelerator = self.accelerator
        eval_loader = accelerator.prepare(eval_loader)
        visible_steps = initial_step
        if accelerator.is_main_process:
            progress_bar = tqdm(total=num_training_steps, desc="Training Steps")
        while visible_steps <= num_training_steps:
            ckpt_path = os.path.join(self.checkpoint_dir, f"step_{visible_steps}")
            if os.path.exists(ckpt_path):
                self.model = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.float32, device_map="cpu")
                model = accelerator.prepare(self.model)
                model.train()
                self.eval(visible_steps, eval_loader, model, save_optimizer_state)
                del self.model, model
                accelerator.free_memory()
            visible_steps += 1
            if accelerator.is_main_process:
                progress_bar.update(1)
            if visible_steps > num_training_steps:
                break

    def evaluate_benchmark(self, benchmark_function: Callable, num_proc: int = 1, is_eval_function: Callable = None, wandb_finish: bool = True):
        mp.set_start_method("spawn", force=True)
        # 1. Find checkpoints
        ckpts = os.listdir(self.checkpoint_dir)
        ckpt_steps = [int(ckpt.split("_")[-1]) for ckpt in ckpts if ckpt.startswith("step_")]
        ckpt_steps = [ckpt_step for ckpt_step in ckpt_steps if is_eval_function is None or is_eval_function(ckpt_step)]
        ckpt_steps.sort(reverse=True)
        if not ckpt_steps:
            print("No checkpoints found.")
            return
        print(f"Found {len(ckpt_steps)} checkpoints. Using {num_proc} GPUs (Processes).")
        available_gpus = list(range(num_proc))
        active_procs = []
        result_queue = mp.Queue()

        # --- 辅助函数：专门负责收信 ---
        def drain_queue():  # 只要有信就一直收，直到收完为止
            while not result_queue.empty():
                try:
                    res_step, res_dict = result_queue.get_nowait()
                    if "error" in res_dict:
                        print(f" -> [Main] Error at step {res_step}: {res_dict['error']}")
                        ckpt_steps.append(res_step)
                        ckpt_steps.sort(reverse=True)
                        continue
                    res_dict = {f"benchmark/{k}": v for k, v in res_dict.items()}
                    res_dict["train_step"] = res_step
                    wandb.log(res_dict)
                    print(f" -> [Main] Logged step {res_step} to WandB.")
                except queue.Empty:
                    break

        # 3. Main Scheduling Loop
        try:
            while ckpt_steps or active_procs:
                # 1. 每次循环第一件事：收信 (防止队列积压导致子进程 put 阻塞)
                drain_queue()

                # 2. 清理已结束的进程，释放 GPU
                for p, gpu_id in active_procs[:]:
                    if not p.is_alive():
                        exit_code = p.exitcode
                        if exit_code != 0:
                            print(f"💥 [FATAL] 发现异常！GPU {gpu_id} 的子进程非正常死亡，Exit Code: {exit_code}")
                            ckpt_steps.sort(reverse=True)
                        p.join()
                        active_procs.remove((p, gpu_id))
                        available_gpus.append(gpu_id)
                        print(f"Process for GPU {gpu_id} finished. GPU released.")

                # 3. 如果有待测的 checkpoint，且有空闲 GPU，就尽可能多地启动进程
                while ckpt_steps and available_gpus:
                    ckpt_step = ckpt_steps.pop(0)
                    gpu_id = available_gpus.pop(0)
                    print(f"Launching step {ckpt_step} on GPU {gpu_id}")
                    p = mp.Process(
                        target=eval_worker,
                        args=(ckpt_step, gpu_id, self.checkpoint_dir, benchmark_function, self.tokenizer, result_queue),
                    )
                    p.daemon = False
                    p.start()
                    active_procs.append((p, gpu_id))
                    # 启动完顺手再收一次信
                    drain_queue()

                # 4. 如果任务还没发完但没 GPU 了，或者任务发完了但还有进程在跑，稍微睡一下避免 CPU 空转
                if (ckpt_steps and not available_gpus) or (not ckpt_steps and active_procs):
                    time.sleep(1) # 建议改成 1 秒，5 秒稍微有点长，响应不够及时

        except Exception as e:
            print(f"Main loop error: {e}")
            traceback.print_exc()

        # 4. Cleanup
        print("Waiting for remaining processes to finish...")
        # 注意：这里也需要边等边收信，防止最后的进程把队列塞满导致死锁
        while active_procs:
            for p, gpu_id in active_procs[:]:
                if not p.is_alive():
                    p.join()
                    active_procs.remove((p, gpu_id))
            drain_queue()
            time.sleep(1)

        print("Finalizing logs...")
        drain_queue() # 最后再确认一次清理干净
        print("All checkpoints evaluated.")
        if wandb_finish:
            wandb.finish()

    def save_checkpoint_and_states(self, steps: int, save_optimizer_state: bool = False):
        pass  # Do not save checkpoint in re-eval only trainer


@torch.no_grad()
def eval_worker(ckpt_step, gpu_id, checkpoint_dir, benchmark_function, tokenizer: str, result_queue):
    """
    Worker 只负责计算并将结果放入 Queue，不直接操作 wandb
    """
    import tempfile

    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    os.environ["LM_EVAL_NUM_PROCESSES"] = "1"

    # ================= 修复: 解决速度慢 (IO 瓶颈) =================
    # 原理：HumanEval 疯狂读写小文件。将其重定向到 /dev/shm (内存)，
    # 速度比 SSD 快 10-100 倍，且不会卡死物理磁盘。
    # 为每个 GPU 进程创建一个独立的内存临时目录
    ram_disk_base = "/dev/shm"
    if os.path.exists(ram_disk_base):
        # 只有 Linux 系统且有权限时生效
        worker_temp_dir = os.path.join(ram_disk_base, f"eval_worker_{gpu_id}")
        os.makedirs(worker_temp_dir, exist_ok=True)
        # 强制修改环境变量，让 tempfile 模块和 lm_eval 使用这个目录
        os.environ["TMPDIR"] = worker_temp_dir
        os.environ["TEMP"] = worker_temp_dir
        os.environ["TMP"] = worker_temp_dir
        # 同时也修改 tempfile 库的全局状态
        tempfile.tempdir = worker_temp_dir
        print(f"[GPU {gpu_id}] Using RAM Disk for temp files: {worker_temp_dir}")
    else:
        print(f"[GPU {gpu_id}] /dev/shm not found, falling back to disk IO (slower).")

    try:
        ckpt_path = os.path.join(checkpoint_dir, f"step_{ckpt_step}")
        print(f"load checkpoint {ckpt_path}")
        model = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16, device_map=f"cuda:{gpu_id}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
        model.eval().requires_grad_(False)
        result = benchmark_function(model, tokenizer)
        if result_queue is not None:
            result_queue.put((ckpt_step, result))

    except Exception as e:
        print(f"[GPU {gpu_id}] Error in checkpoint {ckpt_step}: {e}")
        import traceback
        err_stack = traceback.format_exc() 
        print(f"\n{'='*40}\n🔥 [GPU {gpu_id}] 详细报错栈抓获：\n{err_stack}\n{'='*40}\n", flush=True)
        result_queue.put((ckpt_step, {"error": f"{str(e)}\n{err_stack}"}))

    finally:
        del model
        torch.cuda.empty_cache()
