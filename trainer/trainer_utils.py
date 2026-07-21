import math
import os
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler


# 检查当前进程是否是主进程。
# 在单卡/非分布式场景下，默认当前进程就是主进程；
# 在 DDP 场景下，只有 rank=0 的进程负责打印日志、保存模型等“只做一次”的工作。
def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


# 简单的日志输出封装。
# 这样可以避免多卡训练时每张卡都重复打印相同信息，导致终端输出混乱。
def Logger(content):
    if is_main_process():
        print(content, flush=True)


# 使用带 warm-up 的余弦退火策略动态计算当前 step 对应的学习率。
# 前 warmup_steps 步线性从 0 升到 lr，之后按余弦衰减到 0.1 * lr，
# 有助于训练初期稳定、后期更精细地收敛。
def get_lr(current_step, total_steps, lr, warmup_steps=0):
    if current_step < warmup_steps:
        return lr * current_step / max(warmup_steps, 1)
    progress = (current_step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


# 初始化分布式训练环境。
# 返回值:
# - 非 DDP 模式时返回 0，便于后续代码统一把它当作默认 local_rank 使用；
# - DDP 模式时返回当前进程绑定的本地 GPU 编号。
def init_distributed_mode():
    # 没有从 torchrun / deepspeed 等启动器注入 RANK 环境变量时，
    # 说明当前是普通单进程训练，直接走非分布式分支。
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非DDP模式

    # 使用 NCCL 后端初始化进程组。NCCL 是 PyTorch 在 NVIDIA GPU 上
    # 进行多卡通信时最常用、效率也最高的后端。
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    # 每个进程只绑定到自己负责的那张 GPU，避免多个进程抢占同一张卡。
    torch.cuda.set_device(local_rank)
    return local_rank


# 统一设置随机种子，尽量让实验结果可复现。
# 这里同时覆盖了 Python、NumPy、PyTorch CPU 和 CUDA 的随机状态。
def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 关闭 cuDNN 的自动搜索，换取更稳定的确定性结果。
    # 代价是某些算子的运行速度可能略慢。
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 保存或加载训练检查点。
# 使用方式:
# - 传入 model 时，执行保存逻辑，同时生成:
#   1. 仅模型权重文件，用于后续推理或继续训练时快速加载；
#   2. 完整 resume 文件，包含优化器、epoch、step 等训练状态。
# - 不传入 model 时，执行加载逻辑，优先读取 resume 文件并返回其内容。
def lm_checkpoint(
    lm_config,
    weight="full_sft",
    model=None,
    optimizer=None,
    epoch=0,
    step=0,
    wandb=None,
    save_dir="checkpoints",
    **kwargs,
):
    # 确保保存目录存在，避免首次保存时报路径不存在错误。
    os.makedirs(save_dir, exist_ok=True)

    # 如果当前模型启用了 MoE，则在文件名中追加后缀，避免和普通模型权重混淆。
    moe_path = "_moe" if hasattr(lm_config, "use_moe") and lm_config.use_moe else ""
    ckp_path = f"{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}.pth"
    resume_path = f"{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth"

    if model is not None:
        from torch.nn.parallel import DistributedDataParallel

        # 如果模型被 DDP 包裹，真正的模型参数存放在 model.module 中；
        # 否则直接读取原模型的 state_dict。
        if isinstance(model, DistributedDataParallel):
            state_dict = model.module.state_dict()
        else:
            state_dict = model.state_dict()

        # 先写入临时文件，再原子替换正式文件，避免训练中断时生成损坏的 checkpoint。
        ckp_tmp = ckp_path + ".tmp"
        # 推理权重保存为 half 精度，可显著减少磁盘占用。
        # 这里只影响落盘格式，不会修改当前内存中的模型参数。
        torch.save({k: v.half() for k, v in state_dict.items()}, ckp_tmp)
        os.replace(ckp_tmp, ckp_path)

        wandb_id = None
        if wandb:
            # 兼容不同 wandb 包装形式：
            # 有些对象通过 get_run() 暴露当前 run，有些则直接持有 id 属性。
            if hasattr(wandb, "get_run"):
                run = wandb.get_run()
                wandb_id = getattr(run, "id", None) if run else None
            else:
                wandb_id = getattr(wandb, "id", None)

        # resume 文件保存“完整训练现场”，用于断点续训。
        resume_data = {
            "model": state_dict,  # 全精度模型参数，恢复训练更安全。
            "optimizer": optimizer.state_dict(),  # 优化器动量等状态。
            "epoch": epoch,
            "step": step,
            "world_size": dist.get_world_size()
            if dist.is_initialized()
            else 1,  # 保存训练时 GPU 数量。
            "wandb_id": wandb_id,  # 便于续训时接回原实验记录。
        }

        # kwargs 允许调用方额外传入 scheduler、scaler 等对象或普通状态。
        # 如果对象实现了 state_dict，则保存它的状态；否则直接保存原值。
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, "state_dict"):
                    if isinstance(value, DistributedDataParallel):
                        resume_data[key] = value.module.state_dict()
                    else:
                        resume_data[key] = value.state_dict()
                else:
                    resume_data[key] = value

        resume_tmp = resume_path + ".tmp"
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)

    else:  # 加载模式
        # 优先从 resume 文件恢复，因为其中除了模型权重，还有优化器和训练进度信息。
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location="cpu")
            saved_ws = ckp_data.get("world_size", 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1

            # 如果恢复训练时的 GPU 数量和保存时不同，则按比例修正 step。
            # 这样做是为了尽量保持“等效训练进度”一致，尤其是在基于 step 做
            # 学习率调度、日志记录或保存策略时更合理。
            if saved_ws != current_ws:
                ckp_data["step"] = ckp_data["step"] * saved_ws // current_ws
                Logger(f"GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data['step']}")

            return ckp_data
        return None


# 初始化 tokenizer 和模型，并在需要时加载已有权重。
# 返回:
# - 已移动到指定 device 的模型
# - 对应 tokenizer
def init_model(
    lm_config,
    from_weight="pretrain",
    tokenizer_path=None,
    save_dir=None,
    device="cuda",
):
    from transformers import AutoTokenizer

    from model.model import MindCausalLM

    # 以 trainer 目录为基准反推出项目根目录，避免依赖外部运行时 cwd。
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)

    # 如果没有显式传入 tokenizer 路径，则默认读取项目内置的 tokenizer 资源。
    if tokenizer_path is None:
        tokenizer_path = os.path.join(project_root, "model")

    # 默认将训练输出和权重文件放到项目根目录下的 out 文件夹。
    if save_dir is None:
        save_dir = os.path.join(project_root, "out")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    # 根据配置构建模型结构；此时模型参数仍是随机初始化状态。
    model = MindCausalLM(lm_config)

    if from_weight != "none":
        # 加载权重文件时，同样根据是否启用 MoE 来拼接文件名，
        # 确保配置和权重文件能够正确匹配。
        moe_suffix = "_moe" if hasattr(lm_config, "use_moe") and lm_config.use_moe else ""
        weight_path = f"{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth"

        weights = torch.load(weight_path, map_location=device)

        # strict=False 允许权重和当前模型结构存在部分不完全匹配的情况，
        # 例如增删了一些层、额外缓存参数等，适合微调或兼容性加载场景。
        # 捕获返回值并打印告警，避免权重静默加载错（例如结构改了却没发现）。
        load_result = model.load_state_dict(weights, strict=False)
        if load_result.missing_keys:
            Logger(
                f"[init_model] 警告：以下参数未从权重文件加载（missing_keys）: {load_result.missing_keys}"
            )
        if load_result.unexpected_keys:
            Logger(
                f"[init_model] 警告：权重文件中存在未被使用的参数（unexpected_keys）: {load_result.unexpected_keys}"
            )

    # 统计可训练参数量，方便快速确认模型规模是否符合预期。
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    Logger(f"所加载Model可训练参数：{total_params / 1e6:.3f} 百万")

    return model.to(device), tokenizer


class SkipBatchSampler(Sampler):
    """
    一个支持“跳过前若干个 batch”的采样器包装器。

    典型用途是断点续训:
    当 dataloader 需要从某个 step 继续时，可以跳过已经训练过的 batch，
    而不需要重新从数据集开头完整迭代一遍训练逻辑。
    """

    def __init__(self, sampler, batch_size, skip_batches=0):
        # 底层样本采样器，通常是 RandomSampler / DistributedSampler 等。
        self.sampler = sampler
        # 每个 batch 包含的样本数，用于把 sampler 产出的单个索引重新分组。
        self.batch_size = batch_size
        # 需要跳过的 batch 数量，通常由断点恢复时的 step 推导而来。
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []  # 当前批次
        skipped = 0  # 已跳过的批次数

        for idx in self.sampler:
            batch.append(idx)  # 添加样本到当前批次

            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1  # 增加跳过计数
                    batch = []  # 清空批次，不返回
                    continue  # 跳过这个批次

                # 只有当需要跳过的批次都处理完之后，才真正向外产出 batch。
                yield batch
                batch = []  # 重置批次

        # 处理最后一个“不满 batch_size 的尾批次”。
        # 只有在跳过阶段已经结束后，尾批次才应该被返回。
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        # 向上取整得到总 batch 数，包含最后可能不足一个完整 batch 的情况。
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size

        # 跳过前 skip_batches 个 batch 后，剩余可迭代的 batch 数量不能小于 0。
        return max(0, total_batches - self.skip_batches)
