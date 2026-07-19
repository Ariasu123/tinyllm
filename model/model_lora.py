import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """在冻结的 nn.Linear 上叠加低秩旁路：y = W x + scaling * B A x。

    scaling = alpha / rank，这里取 alpha = 1，即 scaling = 1 / rank，
    与原论文一致，使得切换 rank 时无需重调学习率。
    """

    def __init__(self, original_linear: nn.Linear, rank: int = 8):
        super().__init__()
        assert isinstance(original_linear, nn.Linear)

        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.rank = rank
        self.scaling = 1.0 / rank  # alpha=1，scaling = alpha / rank

        # 冻结原始权重（和 bias，如果有的话）
        self.weight = original_linear.weight
        self.weight.requires_grad = False
        if original_linear.bias is not None:
            self.bias = original_linear.bias
            self.bias.requires_grad = False
        else:
            self.bias = None

        # 新增可训练 LoRA 参数：lora_A (rank, in)，lora_B (out, rank)
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        # lora_B 初始化为 0，保证训练初始时 LoRA 旁路输出为 0，模型行为与原模型一致

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = F.linear(x, self.weight, self.bias)
        lora_out = (x @ self.lora_A.transpose(0, 1)) @ self.lora_B.transpose(0, 1)
        return result + self.scaling * lora_out


def apply_lora(model: nn.Module, rank: int = 8) -> None:
    """遍历模型，把 attention/FFN 里的 nn.Linear 替换为 LoRALinear，并冻结非 LoRA 参数。"""
    target_names = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    def _replace(module: nn.Module):
        for name, child in module.named_children():
            if isinstance(child, nn.Linear) and name in target_names:
                setattr(module, name, LoRALinear(child, rank=rank))
            else:
                _replace(child)

    _replace(model)

    # 除 lora 参数外全部冻结
    for name, param in model.named_parameters():
        param.requires_grad = "lora" in name


def save_lora(model: nn.Module, path: str) -> None:
    """只保存 state_dict 中含 "lora" 的键（lora_A / lora_B）。"""
    dir_name = os.path.dirname(path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    lora_state = {k: v for k, v in model.state_dict().items() if "lora" in k}
    torch.save(lora_state, path)


def load_lora(model: nn.Module, path: str) -> None:
    """加载 LoRA 权重（需先调用 apply_lora 注入 LoRA 结构），非 LoRA 键缺失不报错。"""
    lora_state = torch.load(path, map_location=next(model.parameters()).device)
    model.load_state_dict(lora_state, strict=False)
