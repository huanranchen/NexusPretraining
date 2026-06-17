import math
import torch
from torch import nn, Tensor
from typing import Dict, List, Callable, Tuple
from transformers import PreTrainedModel, PreTrainedTokenizer
from torch.optim import Optimizer

__all__ = [
    "model_distance",
    "large_model_similarity",
    "large_model_similarity_gram",
    "large_model_similarity_sequential",
    "model_norm",
    "single_llm_grad_similarity",
    "two_llm_grad_similarity",
    "optimizer_norm",
    "single_llm_grad_similarity_batch",
    "state_dict_norm",
    "compute_grassmannian_distance",
    "project_into_subspace",
]


@torch.no_grad()
def model_distance(model_a: nn.Module or Dict, model_b: nn.Module or Dict, device="cuda"):
    """
    计算两个模型参数的距离
    """
    l2_square, l1, num_params = 0, 0, 0
    if isinstance(model_a, nn.Module) and isinstance(model_b, nn.Module):
        iterations = zip(model_a.parameters(), model_b.parameters())
    else:
        iterations = zip(model_a.values(), model_b.values())
    for p_a, p_b in iterations:
        cuda_a, cuda_b = p_a.to(device), p_b.to(device)
        l2_square += ((cuda_a - cuda_b) ** 2).sum().item()
        l1 += (cuda_a - cuda_b).abs().sum().item()
        num_params += p_a.numel()
    abs_avg = l1 / num_params
    l2 = math.sqrt(l2_square)
    basin_distance = l2 / math.sqrt(num_params)
    rms_norm = math.sqrt(l2_square / num_params)
    result = dict(l1=l1, l2=l2, abs_avg=abs_avg, basin_distance=basin_distance, rms_norm=rms_norm)
    return result


def model_norm(model: nn.Module, param_type: str = "weight"):
    assert param_type in ["weight", "gradient"]
    num_params = sum([p.numel() for p in model.parameters()])
    l2_square, l1, linf = 0, 0, 0
    for p_a in model.parameters():
        if param_type == "gradient":
            p_a = p_a.grad
        l2_square += (p_a**2).sum().item()
        l1 += p_a.abs().sum().item()
        linf = max(linf, p_a.abs().max().item())
    abs_avg = l1 / num_params
    l2 = math.sqrt(l2_square)
    basin_distance = l2 / math.sqrt(num_params)
    rms_norm = math.sqrt(l2_square / num_params)
    result = dict(l1=l1, l2=l2, abs_avg=abs_avg, basin_distance=basin_distance, linf=linf, rms_norm=rms_norm)
    return result


def state_dict_norm(state_dict: Dict, param_type: str = "weight"):
    assert param_type in ["weight", "gradient"]
    num_params = 0
    l2_square, l1 = 0, 0
    for p_a in state_dict.values():
        if param_type == "gradient":
            p_a = p_a.grad
        l2_square += (p_a**2).sum().item()
        l1 += p_a.abs().sum().item()
        num_params += p_a.numel()
    abs_avg = l1 / num_params
    l2 = math.sqrt(l2_square)
    basin_distance = l2 / math.sqrt(num_params)
    rms_norm = math.sqrt(l2_square / num_params)
    result = dict(l1=l1, l2=l2, abs_avg=abs_avg, basin_distance=basin_distance, rms_norm=rms_norm)
    return result


@torch.no_grad()
def optimizer_norm(optimizer: Optimizer, param_type: str = "momentum"):
    assert param_type in ["second_momentum", "momentum", "exp_avg", "exp_avg_sq", "state1", "state2", "momentum_buffer"]
    num_params, l2_square, l1, linf = 0, 0, 0, 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            if param_type in optimizer.state[p]:
                num_params += p.numel()
                p_a = optimizer.state[p][param_type]
                l2_square += (p_a**2).sum().item()
                l1 += p_a.abs().sum().item()
                linf = max(linf, p_a.abs().max().item())
    abs_avg = l1 / num_params
    l2 = math.sqrt(l2_square)
    basin_distance = l2 / math.sqrt(num_params)
    rms_norm = math.sqrt(l2_square / num_params)
    result = dict(l1=l1, l2=l2, abs_avg=abs_avg, basin_distance=basin_distance, rms_norm=rms_norm)
    return result


def large_model_similarity(g1: Dict, g2: Dict, device: str = "cuda"):
    dot_product = 0
    norm_a, norm_b = 0, 0
    per_param_grad_similarity = dict()
    for (name, p1), (_, p2) in zip(g1.items(), g2.items()):
        # Total similarity
        p1, p2 = p1.to(device), p2.to(device)  # 只to一次device，这里是临时变量，下一轮for循环直接清掉
        cur_dot_product = (p1 * p2).sum().item()
        cur_norm_a, cur_norm_b = (p1**2).sum().item(), (p2**2).sum().item()
        norm_a += cur_norm_a
        norm_b += cur_norm_b
        dot_product += cur_dot_product
        # param wise similarity
        param_wise_similarity = cur_dot_product / (math.sqrt(cur_norm_a) * math.sqrt(cur_norm_b) + 1e-8)
        per_param_grad_similarity[name] = param_wise_similarity
    cosine_similarity = dot_product / (math.sqrt(norm_a) * math.sqrt(norm_b) + 1e-8)
    per_param_grad_similarity_avg = sum(per_param_grad_similarity.values()) / len(per_param_grad_similarity)
    return cosine_similarity, per_param_grad_similarity, per_param_grad_similarity_avg


def large_model_similarity_gram(grads: List[Dict], *args, **kwargs):
    """
    计算梯度列表的余弦相似度，两两之间
    """
    grad_similarities, per_param_grad_similarities = [], []
    for i in range(len(grads)):
        for j in range(i + 1, len(grads)):
            cosine_similarity, per_param_grad_similarity, _ = large_model_similarity(grads[i], grads[j], *args, **kwargs)
            grad_similarities.append(cosine_similarity)
            per_param_grad_similarities.append(per_param_grad_similarity)
    per_param_grad_similarities = {
        name: sum([per_param_grad_similarity[name] for per_param_grad_similarity in per_param_grad_similarities]) / len(per_param_grad_similarities)
        for name in per_param_grad_similarities[0]
    }
    per_param_grad_similarities_avg = sum(per_param_grad_similarities.values()) / len(per_param_grad_similarities)
    return grad_similarities, sum(grad_similarities) / len(grad_similarities), per_param_grad_similarities, per_param_grad_similarities_avg


def large_model_similarity_sequential(grads: List[Dict], *args, **kwargs):
    """
    计算梯度列表的余弦相似度，每次只计算相邻两个梯度的相似度
    """
    if len(grads) <= 1:
        return [0.0], 0.0
    grad_similarities = []
    for i in range(len(grads) - 1):
        grad_similarities.append(large_model_similarity(grads[i], grads[i + 1], *args, **kwargs)[0])
    return grad_similarities, sum(grad_similarities) / len(grad_similarities)


def single_llm_grad_similarity(
    model: PreTrainedModel,
    criterion: Callable,
    text: List[str] = None,
    input_ids: List[Tensor] = None,
    tokenizer: PreTrainedTokenizer = None,
    *args,
    **kwargs,
) -> Tuple[List[float], float]:
    """
    给定文本和模型，计算梯度相似度
    """
    # model.train()
    if input_ids is None:
        input_ids = tokenizer(text)["input_ids"]  # List of Tensor
        input_ids = [torch.tensor(i, device=model.device) for i in input_ids]
    grads = []
    for input in input_ids:  # 1, L
        logits = model(input, return_logits=True).logits
        loss = criterion(logits, input)
        model.zero_grad()
        loss.backward()
        grads.append({name: p.grad.clone().cpu() for name, p in model.named_parameters()})
    model.zero_grad()
    grad_similarities, avg_similarity = large_model_similarity_gram(grads, *args, **kwargs)
    return grad_similarities, avg_similarity


def single_llm_grad_similarity_batch(
    text: List[Dict],
    model: PreTrainedModel,
    criterion: Callable,
    gradient_accumulation_steps: int = 1,
    *args,
    **kwargs,
) -> Tuple[List[float], float]:
    """
    给定batch文本和模型，计算梯度相似度
    """
    # model.train()
    grads = []
    model.zero_grad()
    for step, input in enumerate(text, 1):
        input = {k: v.to(model.device) for k, v in input.items()}
        logits = model(**input, return_logits=True).logits  # in batch. Each input (B, L)
        loss = criterion(logits, input["input_ids"])
        loss.backward()
        if step % gradient_accumulation_steps == 0:
            grads.append({name: p.grad.clone().cpu() for name, p in model.named_parameters()})
            model.zero_grad()
    model.zero_grad()
    grad_similarities, avg_similarity = large_model_similarity_gram(grads, *args, **kwargs)
    return grad_similarities, avg_similarity


def two_llm_grad_similarity(
    text: List[str],
    model_a: PreTrainedModel,
    model_b: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    criterion: Callable,
) -> Tuple[List[float], float]:
    """
    给定文本和两个模型，计算梯度相似度
    """
    # model.train()
    inputs = tokenizer(text)["input_ids"]  # List of List
    grad_similarities = []
    for input in inputs:
        input = torch.tensor([input], device=model_a.device)
        # model a forward
        logits = model_a(input, return_logits=True).logits
        loss = criterion(logits, input)
        model_a.zero_grad()
        loss.backward()
        grads_a = {name: p.grad.clone().cpu() for name, p in model_a.named_parameters()}
        model_a.zero_grad()
        # model b forward
        logits = model_b(input, return_logits=True).logits
        loss = criterion(logits, input)
        model_b.zero_grad()
        loss.backward()
        grads_b = {name: p.grad.clone().cpu() for name, p in model_b.named_parameters()}
        model_b.zero_grad()
        grad_similarities.append(large_model_similarity(grads_a, grads_b))
    return grad_similarities, sum(grad_similarities) / len(grad_similarities)


def compute_grassmannian_distance(ev_list_1: List[Dict[str, Tensor]], ev_list_2: List[Dict[str, Tensor]], verbose: bool = False):
    """
    计算两个子空间之间的主夹角与格拉斯曼距离
    Args:
        ev_list_1: List[Dict[str, Tensor]], 第一个空间的k个向量。注：需要正交化
        ev_list_2: List[Dict[str, Tensor]], 第二个空间的k个向量。注：需要正交化
    """
    k = len(ev_list_1)
    assert len(ev_list_2) == k, "两个子空间的维度(特征向量个数)必须相等"

    # 1. 构建交互矩阵 M (k x k)
    M = torch.zeros((k, k), dtype=torch.float32)

    for i in range(k):
        for j in range(k):
            dot_product = sum((ev_list_1[i][name] * ev_list_2[j][name]).sum().item() for name in ev_list_1[i].keys())
            M[i, j] = dot_product

    # 2. 对 M 进行SVD
    _, S, _ = torch.svd(M)

    # 3. 拦截数值溢出，计算主夹角 (弧度值)
    S = torch.clamp(S, -1.0, 1.0)
    principal_angles_rad = torch.acos(S)

    # 转换为角度制方便人眼阅读
    principal_angles_deg = principal_angles_rad * 180.0 / torch.pi

    # 4. 计算标准的格拉斯曼测地线距离
    grassmann_dist = torch.norm(principal_angles_rad).item()

    # 5. 计算空间重合度指标 (子空间投影能量占比)
    # 如果两个空间完全重合，S 应该全为 1，平方和等于 k
    subspace_overlap = (torch.sum(S**2).item() / k) * 100

    result = {
        "overlap_matrix": M,
        "cosines": S.tolist(),
        "angles_degree": principal_angles_deg.tolist(),
        "grassmann_distance": grassmann_dist,
        "subspace_overlap_ratio": subspace_overlap,
    }

    if verbose:
        print(f"{k}个主方向的余弦相似度 (Cosines): ", [f"{c:.4f}" for c in result["cosines"]])
        print(f"{k}个主方向的物理夹角 (Degrees): ", [f"{d:.2f}°" for d in result["angles_degree"]])
        print(f"格拉斯曼测地线距离 (Grassmannian Distance): {result['grassmann_distance']:.4f}")
        print(f"两个子空间的整体空间重合度: {result['subspace_overlap_ratio']:.2f}%")
        print("=" * 60)

    return result


def project_into_subspace(subspace_vectors: List[Dict[str, Tensor]], target_vector: Dict[str, Tensor], device: str = "cuda") -> Dict[str, Tensor]:
    """
    将目标向量正交投影到标准正交子空间中。
    subspace_vectors需要提前正交化
    """
    coefficients = [sum((target_vector[name].to(device) * q[name].to(device)).sum() for name in target_vector.keys()) for q in subspace_vectors]
    return {name: sum(c * q[name].to(device) for c, q in zip(coefficients, subspace_vectors)) for name in target_vector.keys()}
