import torch
import torch.distributed as dist
from torch import Tensor
from .Muon import adam_update

__all__ = ["get_muon_like_sgdm_optimizer"]


def sgd_alignRMS_update(G: Tensor) -> Tensor:
    K = min(G.size(-2), G.size(-1))
    G = G * (K**0.5) / (torch.norm(G, dim=(-2, -1), keepdim=True) + 1e-7)
    return G


def muon_like_sgdm_update(grad, momentum, beta=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4:  # for the case of conv filters
        update = update.view(len(update), -1)
    update = sgd_alignRMS_update(update)
    update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
    return update


def sgd_update_1d_and_embedding(grad: Tensor, momentum: Tensor, beta: float = 0.95, nesterov: bool = True, name: str = None) -> Tensor:
    momentum.mul_(beta).add_(grad)
    update = grad.add(momentum, alpha=beta) if nesterov else momentum
    if update.ndim == 2:  # Embedding特殊处理
        is_transpose = update.size(-1) > update.size(-2)
        if is_transpose:
            update = update.T
        update = 0.5 * update / ((update**2).mean(dim=-1, keepdim=True).sqrt() + 1e-7)
        if is_transpose:
            update = update.T
    else:
        update = update / ((update**2).mean().sqrt() + 1e-7)
    update = 0.2 * update
    return update


class MuonLikeSGDM(torch.optim.Optimizer):

    def __init__(self, param_groups):
        for group in param_groups:
            if group["optimizer"] == "MuonLikeSGDM":
                group["params"] = sorted(group["params"], key=lambda x: x.size(), reverse=True)
                # defaults
                group["lr"] = group.get("lr", 0.02)
                group["momentum"] = group.get("momentum", 0.95)
                group["weight_decay"] = group.get("weight_decay", 0)
            else:
                # defaults
                group["lr"] = group.get("lr", 3e-4)
                group["betas"] = group.get("betas", (0.9, 0.95))
                group["eps"] = group.get("eps", 1e-10)
                group["weight_decay"] = group.get("weight_decay", 0)
        super().__init__(param_groups, dict())

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["optimizer"] == "MuonLikeSGDM":
                params = group["params"]
                params_pad = params + [torch.empty_like(params[-1])] * (dist.get_world_size() - len(params) % dist.get_world_size())
                for base_i in range(len(params))[:: dist.get_world_size()]:
                    if base_i + dist.get_rank() < len(params):
                        p = params[base_i + dist.get_rank()]
                        if p.grad is None:
                            # continue
                            p.grad = torch.zeros_like(p)  # Force synchronization
                        state = self.state[p]
                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(p)
                        update = muon_like_sgdm_update(p.grad, state["momentum_buffer"], beta=group["momentum"])
                        p.mul_(1 - group["lr"] * group["weight_decay"])
                        p.add_(update.reshape(p.shape), alpha=-group["lr"])
                    dist.all_gather(params_pad[base_i : base_i + dist.get_world_size()], params_pad[base_i + dist.get_rank()])
            elif group["optimizer"] == "Adam":
                for p in group["params"]:
                    if p.grad is None:
                        # continue
                        p.grad = torch.zeros_like(p)  # Force synchronization
                    state = self.state[p]
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] = 0
                    state["step"] += 1
                    update = adam_update(p.grad, state["exp_avg"], state["exp_avg_sq"], state["step"], group["betas"], group["eps"])
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])
            else:
                for p in group["params"]:
                    if p.grad is None:
                        # continue
                        p.grad = torch.zeros_like(p)  # Force synchronization
                    state = self.state[p]
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["step"] = 0
                    state["step"] += 1
                    update = sgd_update_1d_and_embedding(p.grad, state["exp_avg"], beta=group["betas"][0], name=state["name"])
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])

        return loss


def get_muon_like_sgdm_optimizer(
    model: torch.nn.Module,
    muon_lr: float = 0.02,
    adam_lr: float = 3e-4,
    weight_decay: float = 0.02,
    betas: tuple = (0.8, 0.98),
    muon_momentum: float = 0.95,
    config: dict = {"2d_params": "MuonLikeSGDM", "1d_params": "Adam", "embed_params": "Adam"},
    verbose: bool = True,
):
    hidden_weights = [p for n, p in model.named_parameters() if p.ndim >= 2 and not ("embed" in n or "lm_head" in n)]
    hidden_gains_biases = [p for n, p in model.named_parameters() if p.ndim < 2 and not ("embed" in n or "lm_head" in n)]
    nonhidden_params = [p for n, p in model.named_parameters() if ("embed" in n or "lm_head" in n)]
    if verbose:
        print(f"hidden_weights: {len(hidden_weights)}")
        print(f"hidden_gains_biases: {len(hidden_gains_biases)}")
        print(f"nonhidden_params: {len(nonhidden_params)}")
    param_groups = [
        dict(params=hidden_weights, optimizer=config["2d_params"], lr=muon_lr, weight_decay=weight_decay, momentum=muon_momentum),
        dict(params=hidden_gains_biases, optimizer=config["1d_params"], lr=adam_lr, betas=betas, weight_decay=weight_decay),
        dict(params=nonhidden_params, optimizer=config["embed_params"], lr=adam_lr, betas=betas, weight_decay=weight_decay),
    ]
    optimizer = MuonLikeSGDM(param_groups)
    # record names
    for n, p in model.named_parameters():
        optimizer.state[p]["name"] = n
    return optimizer
