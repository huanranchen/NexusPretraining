import torch
import torch.distributed as dist
from .Muon import adam_update, MuonWithAuxAdam
import wandb

__all__ = ["get_nexus_project_muon_optimizer"]


def log_matrix_a_to_wandb(A: torch.Tensor, p_name: str, step: int, sample_size: int = 64):
    """
    将投影矩阵 A 的核心区域以热力图形式上传至 WandB。

    Args:
        A: 投影矩阵 (U_b.T @ G_real @ V_b.T)
        p_name: 参数名称 (用于标签)
        step: 当前训练步数
        sample_size: 取矩阵左上角的尺寸 (默认 64x64)，用于观察对角线对齐情况
    """
    # 1. 只在主进程 Log，且每 100 步（或你设定的频率）执行一次
    if step % 10 != 0 or not (dist.is_initialized() and dist.get_rank() == 0):
        return

    # 2. 只有特定层才 Log (可选，防止层数太多看不过来)
    # 建议只看 Attention 的 Q/K/V 或者 MLP 的第一层
    target_layers = ["layers.0.", "layers.2.", "layers.4.", "layers.8.", "layers.16."]
    if not any(layer in p_name for layer in target_layers):
        return

    with torch.no_grad():
        # 3. 提取核心统计量
        abs_A = A.abs()
        diag_val_abs = torch.diagonal(abs_A)

        # 计算“对齐比”：对角线能量占总能量的比例
        # 这个指标比热力图更能量化 Nexus 和 Vanilla 的共识程度
        alignment_ratio = diag_val_abs.sum() / (abs_A.sum() + 1e-8)
        # 计算负对角线比例
        negative_diagonal_ratio = (torch.diagonal(A) < 0).sum() / diag_val_abs.numel()

        # 4. 矩阵降维/切片 (取左上角 sample_size x sample_size)
        h, w = A.shape
        actual_size = min(h, w, sample_size)
        A_slice = A[:actual_size, :actual_size].detach().cpu().float().numpy()

        # 5. 执行 WandB Log
        wandb.log(
            {
                f"alignment_ratio/{p_name}": alignment_ratio.item(),
                f"negative_diagonal_ratio/{p_name}": negative_diagonal_ratio.item(),
                f"matrix_A_viz/{p_name}": wandb.Image(A_slice),
            },
            step=step,
        )


def zeropower_via_svd_projection(G_basis, G_real, p_name: str = None, step: int = None, mode: str = "diagonal"):
    assert mode in ["muon", "diagonal", "sign"]
    assert G_basis.ndim >= 2, G_real.ndim >= 2
    original_dtype = G_basis.dtype
    G_basis, G_real = G_basis.float(), G_real.float()
    G_basis = G_basis / (G_basis.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    G_real = G_real / (G_real.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    U_b, S_b, Vh_b = torch.linalg.svd(G_basis, full_matrices=False)
    # U_r, S_r, Vh_r = torch.linalg.svd(G_real, full_matrices=False)

    A = U_b.T @ G_real @ Vh_b.T
    log_matrix_a_to_wandb(A, p_name, step)
    log_matrix_a_to_wandb(torch.diag_embed(S_b), p_name + "-VanillaGrad", step)
    if mode == "muon":
        A = torch.diag_embed(torch.diagonal(A).abs().sign())  # Baseline：Muon
    elif mode == "diagonal":
        A = torch.diag_embed(torch.diagonal(A).sign())  # 方案1: Diagonal方案
    elif mode == "sign":
        A = A.sign()  # 方案2: Sign方案

    X_ortho = U_b @ A @ Vh_b
    return X_ortho.to(original_dtype)


def nexus_project_muon_update(grad, nexus_grad, momentum, nexus_momentum, beta=0.95, nesterov=True, p_name: str = None, step: int = None):
    momentum.lerp_(grad, 1 - beta)
    nexus_momentum.lerp_(nexus_grad, 1 - beta)

    update_grad = grad.lerp_(momentum, beta) if nesterov else momentum
    update_nexus = nexus_grad.lerp_(nexus_momentum, beta) if nesterov else nexus_momentum
    if update_grad.ndim == 4:  # for the case of conv filters
        update_grad = update_grad.view(len(update_grad), -1)
        update_nexus = update_nexus.view(len(update_nexus), -1)
    update = zeropower_via_svd_projection(update_grad, update_nexus, p_name, step)
    update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
    return update


# ---------------------------------------- Decoupled Update baseline -----------------------------------


def zeropower_via_svd_decoupled(m_basis, m_regularizer, *args, **kwargs):
    """
    m_basis: momentum of loss_grad
    m_regularizer: momentum of nexus_regularizer
    """
    assert m_basis.ndim >= 2 and m_regularizer.ndim >= 2
    K = min(m_basis.size(-2), m_basis.size(-1))
    original_dtype = m_basis.dtype
    m_basis, m_regularizer = m_basis.float(), m_regularizer.float()

    m_basis = m_basis / (m_basis.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    m_regularizer = m_regularizer / (m_regularizer.norm(dim=(-2, -1), keepdim=True) + 1e-7)

    U_b, _, Vh_b = torch.linalg.svd(m_basis, full_matrices=False)
    orthogonalized_loss_grad = U_b @ Vh_b

    # 针对nexus_regularizer处理
    # 方案1: align RMS norm
    m_regularizer = m_regularizer * (K**0.5)

    result = orthogonalized_loss_grad + m_regularizer * 0.04
    return result.to(original_dtype)


def nexus_decoupled_muon_update(loss_grad, nexus_grad, momentum, nexus_momentum, beta=0.95, nesterov=True, *args, **kwargs):
    nexus_regularizer = nexus_grad
    beta_nexus = beta
    beta_nexus = 0

    momentum.lerp_(loss_grad, 1 - beta)
    nexus_momentum.lerp_(nexus_regularizer, 1 - beta_nexus)
    # nesterov momentum
    update_grad = loss_grad.lerp_(momentum, beta) if nesterov else momentum
    update_nexus = nexus_regularizer.lerp_(nexus_momentum, beta_nexus) if nesterov else nexus_momentum
    if update_grad.ndim == 4:  # for the case of conv filters
        update_grad = update_grad.view(len(update_grad), -1)
        update_nexus = update_nexus.view(len(update_nexus), -1)
    update = zeropower_via_svd_decoupled(update_grad, update_nexus)
    update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
    return update


# ---------------------------------------- Optimizer -----------------------------------

update_function = nexus_decoupled_muon_update


class NexusProjectMuon(MuonWithAuxAdam):
    def __init__(self, param_groups):
        super(NexusProjectMuon, self).__init__(param_groups)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                params = group["params"]
                params_pad = params + [torch.empty_like(params[-1])] * (dist.get_world_size() - len(params) % dist.get_world_size())
                for base_i in range(len(params))[:: dist.get_world_size()]:
                    if base_i + dist.get_rank() < len(params):
                        p = params[base_i + dist.get_rank()]
                        if p.grad is None:
                            # continue
                            p.grad = torch.zeros_like(p)  # Force synchronization
                        state = self.state[p]
                        if len(state) == 0:
                            state["momentum_buffer"] = torch.zeros_like(p)
                            state["nexus_gradient_momentum_buffer"] = torch.zeros_like(p)
                            state["step"] = 0
                        state["step"] += 1
                        update = update_function(
                            p.grad,
                            p.nexus_grad,
                            state["momentum_buffer"],
                            state["nexus_gradient_momentum_buffer"],
                            beta=group["momentum"],
                            p_name=p.p_name,
                            step=state["step"],
                        )
                        p.mul_(1 - group["lr"] * group["weight_decay"])
                        p.add_(update.reshape(p.shape), alpha=-group["lr"])
                    dist.all_gather(params_pad[base_i : base_i + dist.get_world_size()], params_pad[base_i + dist.get_rank()])
            else:
                for p in group["params"]:
                    if p.grad is None:
                        # continue
                        p.grad = torch.zeros_like(p)  # Force synchronization
                    state = self.state[p]
                    if len(state) == 0:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] = 0
                    state["step"] += 1
                    update = adam_update(p.grad, state["exp_avg"], state["exp_avg_sq"], state["step"], group["betas"], group["eps"])
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])

        return loss


def get_nexus_project_muon_optimizer(
    model: torch.nn.Module,
    muon_lr: float = 0.02,
    adam_lr: float = 3e-4,
    weight_decay: float = 0.02,
    betas: tuple = (0.8, 0.98),
    muon_momentum: float = 0.95,
    verbose: bool = True,
):
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=adam_lr, betas=betas, weight_decay=weight_decay)
    To replace the above, do the following:
    """
    hidden_weights = [p for n, p in model.named_parameters() if p.ndim >= 2 and not ("embed" in n or "lm_head" in n)]
    hidden_gains_biases = [p for n, p in model.named_parameters() if p.ndim < 2 and not ("embed" in n or "lm_head" in n)]
    nonhidden_params = [p for n, p in model.named_parameters() if ("embed" in n or "lm_head" in n)]
    if verbose:
        print(f"hidden_weights: {len(hidden_weights)}")
        print(f"hidden_gains_biases: {len(hidden_gains_biases)}")
        print(f"nonhidden_params: {len(nonhidden_params)}")
    param_groups = [
        dict(params=hidden_weights, use_muon=True, lr=muon_lr, weight_decay=weight_decay, momentum=muon_momentum),
        dict(params=hidden_gains_biases + nonhidden_params, use_muon=False, lr=adam_lr, betas=betas, weight_decay=weight_decay),
    ]
    optimizer = NexusProjectMuon(param_groups)
    for name, p in model.named_parameters():
        p.p_name = name
    return optimizer
