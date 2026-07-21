import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_SAVE_DIR = os.path.join(PROJECT_ROOT, "out")

__package__ = "trainer"
sys.path.append(PROJECT_ROOT)

import argparse  # 命令行参数解析
import time  # 时间统计
import warnings  # 警告控制
from contextlib import nullcontext  # 上下文管理器

import torch
import torch.distributed as dist  # 分布式训练支持
from torch import optim  # 优化器
from torch.nn.parallel import DistributedDataParallel  # 分布式数据并行
from torch.utils.data import DataLoader, DistributedSampler  # 数据加载器

from dataset.lm_dataset import PretrainDataset
from model.model import MindConfig
from trainer.trainer_utils import (  # 训练工具函数
    Logger,
    SkipBatchSampler,
    get_lr,
    init_distributed_mode,
    init_model,
    is_main_process,
    lm_checkpoint,
    setup_seed,
)

# 忽略警告信息，保持输出清洁
warnings.filterwarnings("ignore")


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    """
    执行一个 epoch 的预训练主循环。

    这个函数负责把“数据读取 -> 前向计算 -> loss 处理 -> 反向传播 ->
    梯度累积 -> 参数更新 -> 日志打印 -> 周期性保存”串成一个完整的训练闭环。

    参数:
        epoch (int):
            当前正在训练的 epoch 下标，通常从 0 开始。
            打印日志时会显示为 `epoch + 1`，更符合人的阅读习惯。
        loader (DataLoader):
            当前 epoch 对应的数据加载器。它每次迭代会返回一个 batch，
            这里约定返回 `(input_ids, labels, attention_mask)` 三个张量。
        iters (int):
            当前 epoch 预计要走的总 step 数。这个值不仅用于日志展示，
            也参与学习率调度计算，因此它代表的是“这一轮训练按计划会执行多少步”。
        start_step (int, optional):
            断点续训时的起始 step。默认值为 0，表示从本轮第一个 batch 开始训练；
            如果中途恢复，则可能从一个非零 step 开始继续。
        wandb (optional):
            实验跟踪对象。传入时会在训练过程中记录 loss、学习率、耗时等信息；
            不传时则只在控制台打印日志。

    依赖的外部对象:
        - `args`: 保存训练配置，例如设备、学习率、梯度累积步数等
        - `model`: 当前训练中的语言模型
        - `optimizer`: 优化器
        - `scaler`: AMP 梯度缩放器，用于 float16 混合精度训练
        - `autocast_ctx`: 自动混合精度上下文
        - `lm_config` / `checkpoint_dir`: 保存模型时使用

    注意:
        1. 这里的 `step` 是“当前 epoch 内的步数”，不是完整训练生命周期的全局步数。
           真正用于学习率调度的全局进度，是通过 `epoch * iters + step` 近似得到的。
        2. `loss` 在 backward 之前会除以 `accumulation_steps`，这是标准的梯度累积做法，
           这样累计多个小 batch 后，其等效梯度规模和一个大 batch 接近。
        3. 保存模型时既会保存一个 half 精度权重文件，也会保存完整的 resume checkpoint，
           前者更适合加载推理，后者更适合断点续训。
    """
    # 记录当前 epoch 的起始时间，后面用来估算本轮已经花费的时间和剩余耗时。
    start_time = time.time()

    # enumerate 的起始值使用 start_step + 1，而不是默认的 0。
    # 这样做的原因是:
    # 1. 日志展示时 step 从 1 开始更直观；
    # 2. 断点续训时，如果前面已经训练过若干 step，这里可以无缝接着编号往下走。
    for step, (input_ids, labels, attention_mask) in enumerate(loader, start=start_step + 1):
        # 将一个 batch 中的所有输入张量移动到目标设备。
        # 这里通常是 GPU，也可能在调试场景下是 CPU。
        # 如果不显式 `.to(args.device)`，模型和数据不在同一设备上会直接报错。
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        attention_mask = attention_mask.to(args.device)

        # - `epoch * iters` 表示前面完整 epoch 大约已经走过的步数`+ step` 表示当前 epoch 内已经进行到第几步
        # `args.epochs * iters`:- 表示整个训练过程计划执行的总步数，用作学习率衰减的分母
        warmup_steps = int(args.epochs * iters * args.warmup_ratio)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, warmup_steps)

        # 优化器可能包含多个 param_group。
        # 这里统一把每个参数组的学习率都更新为当前 step 对应的值。
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # 在 autocast 上下文中执行前向计算。
        with autocast_ctx:
            # 前向传播。
            # 模型内部会基于 `input_ids` 预测下一个 token，并结合 `labels`
            # 自动计算语言模型的训练 loss。
            # 同时把 attention_mask 传进去，确保 padding 位置不会参与有效计算，
            # 也避免因无效 token 干扰注意力分布。
            res = model(input_ids, labels=labels, attention_mask=attention_mask)

            # 总 loss 由两部分组成:
            # 1. `res.loss`: 主任务损失，通常是语言模型的交叉熵损失
            # 2. `res.aux_loss`: 辅助损失，常见于带路由/正则/专家平衡项的结构
            loss = res.loss + res.aux_loss

            # 梯度累积的关键步骤:
            # 如果我们希望累计 N 个小 batch 再做一次参数更新，
            # 那么每个小 batch 的 loss 需要先除以 N，再 backward。
            # 这样累计起来的总梯度量级，才近似于一次“大 batch”训练的结果。
            loss = loss / args.accumulation_steps

        # 使用 AMP 的梯度缩放器来执行反向传播。
        # 对 float16 而言，直接 backward 有时会因为梯度太小而下溢；
        # scaler 会先把 loss 放大，再在更新前适时还原。
        scaler.scale(loss).backward()

        # 只有累计到指定步数时，才真正执行一次参数更新。
        # 例如 accumulation_steps = 8 时:
        # - 前 7 个 step 只累计梯度
        # - 第 8 个 step 才 step/update/zero_grad
        if step % args.accumulation_steps == 0:
            # 在做梯度裁剪之前，必须先把被 scaler 放大的梯度还原回真实值。
            # 否则裁剪阈值会失真，导致裁剪行为不符合预期。
            scaler.unscale_(optimizer)

            # 梯度裁剪可以抑制梯度爆炸，尤其对较深网络、长序列训练更有帮助。
            # 当梯度范数超过阈值时，会被整体缩放到 `args.grad_clip` 附近。
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            # `scaler.step(optimizer)`:
            # - 如果当前梯度正常，则执行一次优化器更新
            scaler.step(optimizer)

            # 根据当前梯度是否稳定，动态调整 loss scale。
            # 这一步对 float16 混合精度训练尤其重要。
            scaler.update()

            # 清空上一轮累计的梯度，为下一次累积窗口做准备。
            # `set_to_none=True` 通常会比置零更省内存，也更高效。
            optimizer.zero_grad(set_to_none=True)

        # 到达日志间隔，或者这是当前 epoch 的最后一步时，打印训练信息。
        if step % args.log_interval == 0 or step == iters:
            # 已经花费的总时间，用于估算当前 epoch 的训练进度。
            spend_time = time.time() - start_time

            # 前面为了梯度累积把 loss 除过 accumulation_steps，
            # 这里打印时再乘回来，得到更符合直觉的“原始 batch loss”。
            current_loss = loss.item() * args.accumulation_steps

            # 取优化器最后一个参数组的学习率作为当前展示值。
            # 在当前实现里所有参数组都被设置为同一个 lr，因此读任何一个都可以。
            current_lr = optimizer.param_groups[-1]["lr"]

            # 粗略估算当前 epoch 剩余时间（分钟）。
            # 计算思路:
            # - `spend_time / (step + 1)` 近似每一步平均耗时
            # - 乘 `iters` 估算整个 epoch 总耗时
            # - 再减去已花费时间，得到剩余时间
            #
            # 这里使用整数除法，结果是一个较粗粒度的分钟数。
            eta_min = spend_time / (step + 1) * iters // 60 - spend_time // 60

            Logger(
                f"Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}) loss:{current_loss:.6f} lr:{current_lr:.12f} epoch_Time:{eta_min}min:"
            )

            # 如果启用了实验跟踪，同时把关键指标上报到 wandb / swanlab。
            # 这样训练过程就可以在外部面板中可视化查看。
            if wandb:
                wandb.log({"loss": current_loss, "lr": current_lr, "epoch_Time": eta_min})

        # 按固定间隔保存模型，或者在本轮最后一步强制保存一次。
        # 保存操作只在主进程执行，避免 DDP 多个进程同时写同一路径。
        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            # 进入 eval 模式后，dropout 等训练态行为会被关闭。
            # 虽然这里只是保存而不是验证，但切到 eval 可以保证拿到更“干净”的权重状态。
            model.eval()

            # 如果模型启用了 MoE，则在权重文件名中加后缀，避免与普通模型混淆。
            moe_suffix = "_moe" if hasattr(lm_config, "use_moe") and lm_config.use_moe else ""
            ckp = f"{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth"

            # DDP 包裹后的模型真实参数存放在 `model.module` 中；
            # 非 DDP 场景则直接从 `model` 读取。
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                state_dict = model.module.state_dict()
            else:
                state_dict = model.state_dict()

            # 纯权重文件转为 half 精度再保存，主要目的是减少磁盘占用。
            # 这种文件更适合部署或后续快速加载；
            # 但为了稳妥续训，完整 checkpoint 仍然会另外保存一份原始训练状态。
            state_dict = {k: v.half() for k, v in state_dict.items()}
            torch.save(state_dict, ckp)

            # 同时保存训练时的结构配置（config.json），供 eval / 推理直接读取。
            # DDP 时真正的模型在 model.module 中。
            config_model = (
                model.module
                if isinstance(model, torch.nn.parallel.DistributedDataParallel)
                else model
            )
            config_model.config.save_pretrained(args.save_dir)

            # 保存完整训练现场，包括:
            # - 模型参数
            # - 优化器状态
            # - AMP scaler 状态
            # - 当前 epoch / step
            # - wandb 运行 id
            #
            # 这份数据主要服务于断点续训，而不是推理部署。
            lm_checkpoint(
                lm_config,
                weight=args.save_weight,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                step=step,
                wandb=wandb,
                save_dir=checkpoint_dir,
            )

            # 保存结束后恢复到 train 模式，继续后续 batch 的训练。
            model.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mind Pretraining")

    # ========== 基础训练参数 ==========
    parser.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR, help="模型保存目录")
    parser.add_argument("--save_weight", default="pretrain", type=str, help="保存权重的前缀名")
    parser.add_argument(
        "--epochs", type=int, default=1, help="训练轮数（建议1轮zero或2-6轮充分训练）"
    )
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率")

    # ========== 硬件和性能参数 ==========
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="训练设备",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=1, help="数据加载线程数")

    # ========== 训练策略参数 ==========
    parser.add_argument("--accumulation_steps", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=100, help="模型保存间隔")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="学习率 warm-up 步数占总步数的比例")

    # ========== 模型架构参数 ==========
    parser.add_argument("--hidden_size", default=512, type=int, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", default=8, type=int, help="隐藏层数量")
    parser.add_argument("--max_seq_len", default=512, type=int, help="训练的最大截断长度")
    parser.add_argument(
        "--use_moe",
        default=0,
        type=int,
        choices=[0, 1],
        help="MoE 暂时注释停用；该参数当前仅保留兼容",
    )

    # ========== 数据和恢复参数 ==========
    parser.add_argument(
        "--data_path",
        type=str,
        default=os.path.join(PROJECT_ROOT, "dataset", "pretrain_t2t_mini.jsonl"),
        help="预训练数据路径",
    )
    parser.add_argument(
        "--from_weight",
        default="none",
        type=str,
        help="基于哪个权重训练，为none则从头开始",
    )
    parser.add_argument(
        "--from_resume",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否自动检测&续训（0=否，1=是）",
    )

    # ========== 实验跟踪参数 ==========
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="TinyLLM-Pretrain", help="wandb项目名")

    # 解析命令行参数
    args = parser.parse_args()
    args.save_dir = os.path.abspath(args.save_dir)
    checkpoint_dir = os.path.join(args.save_dir, "checkpoints")

    # ========== 1. 初始化环境和随机种子 ==========
    """
    📚 分布式训练初始化知识点：
    - local_rank: 当前进程在本机上的GPU编号
    - 随机种子: 确保不同进程有不同但可复现的随机序列
    - 这样既保证了随机性，又保证了可复现性
    """
    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"  # 分布式训练时使用对应的GPU

    # 📚 随机种子设置知识点
    # 不同进程使用不同的种子，避免数据采样完全相同
    # 42是基础种子，每个进程加上自己的rank保证不同
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    # ========== 2. 配置目录、模型参数、检查点 ==========
    """
    📚 模型配置和检查点管理：
    - 创建保存目录
    - 构建模型配置对象
    - 尝试加载断点续训数据
    """
    os.makedirs(args.save_dir, exist_ok=True)  # 确保保存目录存在

    # 创建TinyLLM模型配置
    lm_config = MindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=bool(args.use_moe),
    )

    # 📚 断点续训知识点
    # 如果开启了断点续训，尝试加载之前的训练状态
    ckp_data = (
        lm_checkpoint(lm_config, weight=args.save_weight, save_dir=checkpoint_dir)
        if args.from_resume == 1
        else None
    )

    # ========== 3. 设置混合精度 ==========
    """
    📚 混合精度训练知识点：
    - bfloat16: Google开发，数值范围大，更稳定
    - float16: 标准半精度，节省内存但可能溢出
    - autocast: 自动选择精度，关键运算用float32
    """
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    # 📚 上下文管理器知识点
    # CPU不支持autocast，使用nullcontext作为空操作
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    # ========== 4. 配置WandB实验跟踪 ==========
    """
    📚 实验跟踪系统知识点：
    - WandB: 实验管理平台，记录训练过程
    - SwanLab: 国产替代方案
    - 支持断点续训时恢复到同一个实验
    """
    wandb = None
    if args.use_wandb and is_main_process():
        # 使用SwanLab作为WandB的替代
        import swanlab as wandb

        # 📚 实验恢复知识点
        # 如果有检查点数据，获取之前的wandb_id来恢复实验
        wandb_id = ckp_data.get("wandb_id") if ckp_data else None
        resume = "must" if wandb_id else None  # 必须恢复到指定实验

        # 构建实验名称，包含关键超参数
        wandb_run_name = f"TinyLLM-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # ========== 5. 定义模型、数据、优化器 ==========
    """
    📚 训练组件初始化：
    - 模型: 根据配置创建TinyLLM模型
    - 数据集: 加载预训练数据
    - 采样器: 分布式训练的数据分配
    - 优化器: AdamW优化器
    - 缩放器: 混合精度训练的梯度缩放
    """
    # 初始化模型和分词器
    model, tokenizer = init_model(
        lm_config, args.from_weight, save_dir=args.save_dir, device=args.device
    )

    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)

    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None

    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == "float16"))

    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    start_epoch, start_step = 0, 0
    if ckp_data:
        # 恢复模型参数
        model.load_state_dict(ckp_data["model"])
        # 恢复优化器状态（动量、方差估计等）
        optimizer.load_state_dict(ckp_data["optimizer"])
        # 恢复梯度缩放器状态
        scaler.load_state_dict(ckp_data["scaler"])
        # 恢复训练进度
        start_epoch = ckp_data["epoch"]
        start_step = ckp_data.get("step", 0)

    if dist.is_initialized():
        # 📚 RoPE位置编码特殊处理
        # freqs_cos, freqs_sin是位置编码缓存，不需要梯度同步
        model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
        model = DistributedDataParallel(model, device_ids=[local_rank])

    for epoch in range(start_epoch, args.epochs):
        # 📚 分布式采样器epoch设置
        # 每个epoch设置不同的随机种子，确保数据顺序随机化
        if train_sampler:
            train_sampler.set_epoch(epoch)

        # 📚 断点续训逻辑
        if epoch == start_epoch and start_step > 0:  # 第一个epoch且存在检查点
            # 使用跳批采样器，跳过已训练的数据
            batch_sampler = SkipBatchSampler(
                train_sampler or range(len(train_ds)), args.batch_size, start_step
            )
            loader = DataLoader(
                train_ds,
                batch_sampler=batch_sampler,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            Logger(
                f"Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始"
            )
            train_epoch(epoch, loader, len(loader) + start_step, start_step, wandb)
        else:  # 默认从头开始
            loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=(train_sampler is None),
                sampler=train_sampler,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            train_epoch(epoch, loader, len(loader), 0, wandb)
