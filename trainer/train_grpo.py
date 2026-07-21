import argparse
import gc
import os
import re
import sys
import warnings
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModel, AutoTokenizer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_SAVE_DIR = os.path.join(PROJECT_ROOT, "out")

__package__ = "trainer"
sys.path.append(PROJECT_ROOT)

from dataset.lm_dataset import RLAIFDataset
from model.model import MindConfig
from trainer.trainer_utils import (
    Logger,
    SkipBatchSampler,
    init_distributed_mode,
    init_model,
    is_main_process,
    lm_checkpoint,
    setup_seed,
)

warnings.filterwarnings("ignore")


def calculate_rewards(prompts, responses, reward_model, reward_tokenizer):
    def reasoning_model_reward(rewards_tensor):
        pattern = r"^<think>\n.*?\n</think>\n<answer>\n.*?\n</answer>$"
        pattern2 = r"^<think>\n.*?\n</think>\n\n<answer>\n.*?\n</answer>$"

        format_rewards = []
        for response in responses:
            matched = re.match(pattern, response, re.S) or re.match(pattern2, response, re.S)
            format_rewards.append(0.5 if matched else 0.0)
        rewards_tensor += torch.tensor(format_rewards, device=args.device)

        def mark_num(text):
            reward = 0.0
            if text.count("<think>") == 1:
                reward += 0.25
            if text.count("</think>") == 1:
                reward += 0.25
            if text.count("<answer>") == 1:
                reward += 0.25
            if text.count("</answer>") == 1:
                reward += 0.25
            return reward

        rewards_tensor += torch.tensor(
            [mark_num(response) for response in responses], device=args.device
        )
        return rewards_tensor

    rewards = torch.zeros(len(responses), device=args.device)
    if args.reasoning == 1:
        rewards = reasoning_model_reward(rewards)

    # 推理性质的打分：不需要梯度，包上 autocast 保持与训练前向一致的精度
    with torch.no_grad(), autocast_ctx:
        reward_model_scores = []
        scale = 3.0

        for i, prompt in enumerate(prompts):
            pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
            matches = re.findall(pattern, prompt, re.DOTALL)
            messages = [{"role": role, "content": content.strip()} for role, content in matches]

            for j in range(args.num_generations):
                response_idx = i * args.num_generations + j
                response = responses[response_idx]
                tmp_chat = messages + [{"role": "assistant", "content": response}]
                score = reward_model.get_score(reward_tokenizer, tmp_chat)
                score = max(min(score, scale), -scale)

                if args.reasoning == 1:
                    answer_match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
                    if answer_match:
                        answer_content = answer_match.group(1).strip()
                        answer_chat = messages + [{"role": "assistant", "content": answer_content}]
                        answer_score = reward_model.get_score(reward_tokenizer, answer_chat)
                        answer_score = max(min(answer_score, scale), -scale)
                        score = score * 0.4 + answer_score * 0.6

                reward_model_scores.append(score)

        rewards += torch.tensor(reward_model_scores, device=args.device)

    return rewards


def grpo_train_epoch(
    epoch,
    loader,
    iters,
    ref_model,
    reward_model,
    reward_tokenizer,
    start_step=0,
    wandb=None,
):
    for step, batch in enumerate(loader, start=start_step + 1):
        prompts = batch["prompt"]

        prompt_inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
            add_special_tokens=False,
        ).to(args.device)

        if args.max_seq_len:
            prompt_inputs["input_ids"] = prompt_inputs["input_ids"][:, -args.max_seq_len :]
            prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][
                :, -args.max_seq_len :
            ]

        # generate 属于推理，不需要梯度；包上 autocast 与训练前向保持一致的精度
        with torch.no_grad(), autocast_ctx:
            model_for_gen = model.module if isinstance(model, DistributedDataParallel) else model
            outputs = model_for_gen.generate(
                **prompt_inputs,
                max_new_tokens=args.max_gen_len,
                do_sample=True,
                temperature=0.8,
                num_return_sequences=args.num_generations,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # 左 padding 下 prompt 右端对齐，generate 输出 = 原输入（含 pad）+ 新 token，
        # 因此 response 起点固定为输入序列长度，与 padding 无关。
        completion_ids = outputs[:, prompt_inputs["input_ids"].size(1) :]

        # 返回 (per_token_logps, aux_loss)；aux_loss 用于 MoE 辅助损失，dense 时为 0/None
        def get_per_token_logps(mdl, input_ids, n_keep):
            input_ids = input_ids.detach().clone() if input_ids.is_inference() else input_ids
            res = mdl(input_ids=input_ids, logits_to_keep=n_keep + 1)
            logits = res.logits[:, :-1, :]
            per_token_logps = []
            for logits_row, ids_row in zip(logits, input_ids[:, -n_keep:]):
                ids_row = ids_row.detach().clone() if ids_row.is_inference() else ids_row
                token_logps = torch.gather(
                    logits_row.log_softmax(dim=-1), 1, ids_row.unsqueeze(1)
                ).squeeze(1)
                per_token_logps.append(token_logps)
            return torch.stack(per_token_logps), getattr(res, "aux_loss", None)

        # 训练前向（需要梯度），包上 autocast
        with autocast_ctx:
            per_token_logps, aux_loss = get_per_token_logps(model, outputs, completion_ids.size(1))
        with torch.no_grad(), autocast_ctx:
            ref_per_token_logps, _ = get_per_token_logps(ref_model, outputs, completion_ids.size(1))

        completions = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        rewards = calculate_rewards(prompts, completions, reward_model, reward_tokenizer).to(
            args.device
        )

        grouped_rewards = rewards.view(-1, args.num_generations)
        mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)
        std_r = grouped_rewards.std(dim=1).repeat_interleave(args.num_generations)
        advantages = torch.clamp((rewards - mean_r) / (std_r + 1e-4), -10, 10)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        is_eos = completion_ids == tokenizer.eos_token_id
        eos_idx = torch.full(
            (is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=args.device
        )
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        completion_mask = (
            torch.arange(is_eos.size(1), device=args.device).expand(is_eos.size(0), -1)
            <= eos_idx.unsqueeze(1)
        ).int()

        kl_div = ref_per_token_logps - per_token_logps
        per_token_kl = torch.exp(kl_div) - kl_div - 1
        per_token_loss = -(
            torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
            - args.beta * per_token_kl
        )

        loss = (per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)
        loss = loss.mean()
        # MoE 辅助损失（aux_loss 不存在或为 None 时跳过，保持 dense 兼容）
        if aux_loss is not None:
            loss = loss + aux_loss
        # 梯度累积：loss 先除以累积步数再 backward
        loss = loss / args.accumulation_steps
        loss.backward()

        if step % args.accumulation_steps == 0:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if step % args.log_interval == 0 or step == iters:
            policy_loss_val = loss.item()
            avg_reward_val = rewards.mean().item()
            avg_len_val = completion_mask.sum(dim=1).float().mean().item()
            current_lr = optimizer.param_groups[0]["lr"]

            Logger(
                f"Epoch: {epoch + 1}, Step: {step}/{iters}, "
                f"Actor Loss: {policy_loss_val:.6f}, Reward: {avg_reward_val:.6f}, "
                f"Avg Response Len: {avg_len_val:.2f}, LR: {current_lr:.2e}"
            )

            if wandb and is_main_process():
                wandb.log(
                    {
                        "policy_loss": policy_loss_val,
                        "reward": avg_reward_val,
                        "avg_response_len": avg_len_val,
                        "advantages_mean": advantages.mean().item(),
                        "learning_rate": current_lr,
                    }
                )

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = "_moe" if lm_config.use_moe else ""
            ckp = f"{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth"
            state_dict = (
                model.module.state_dict()
                if isinstance(model, DistributedDataParallel)
                else model.state_dict()
            )
            torch.save({k: v.half() for k, v in state_dict.items()}, ckp)

            # 同时保存训练时的结构配置（config.json），供 eval / 推理直接读取
            config_model = model.module if isinstance(model, DistributedDataParallel) else model
            config_model.config.save_pretrained(args.save_dir)

            lm_checkpoint(
                lm_config,
                weight=args.save_weight,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                step=step,
                wandb=wandb,
                save_dir=checkpoint_dir,
                scheduler=scheduler,
            )
            model.train()

        del prompt_inputs, outputs, completion_ids, per_token_logps, ref_per_token_logps
        del (
            completions,
            rewards,
            grouped_rewards,
            mean_r,
            std_r,
            advantages,
            completion_mask,
        )
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="TinyLLM GRPO (Group Relative Policy Optimization)"
    )

    parser.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR, help="模型保存目录")
    parser.add_argument("--save_weight", default="grpo", type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=8e-8, help="初始学习率")

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="训练设备",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=1, help="数据加载线程数")

    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=1, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=10, help="模型保存间隔")

    parser.add_argument("--hidden_size", default=512, type=int, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", default=8, type=int, help="隐藏层数量")
    parser.add_argument(
        "--use_moe",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否使用MoE架构（0=否，1=是）",
    )

    parser.add_argument("--max_seq_len", default=66, type=int, help="Prompt最大长度")
    parser.add_argument("--max_gen_len", type=int, default=1536, help="生成的最大长度")

    parser.add_argument(
        "--data_path",
        type=str,
        default=os.path.join(PROJECT_ROOT, "dataset", "rlaif-mini.jsonl"),
        help="RLAIF数据路径",
    )
    parser.add_argument("--num_generations", type=int, default=8, help="每个prompt生成的样本数")
    parser.add_argument("--beta", type=float, default=0.02, help="KL惩罚系数")
    # 默认 reasoning=0：base_weight 使用 full_sft（仓库没有产出 reason 权重的训练脚本）
    parser.add_argument(
        "--reasoning",
        type=int,
        default=0,
        choices=[0, 1],
        help="推理模型类型（0=普通模型，1=推理模型）",
    )
    parser.add_argument(
        "--reward_model_path",
        type=str,
        default="internlm/internlm2-1_8b-reward",
        help="Reward模型路径（本地路径或 HuggingFace hub id）",
    )
    parser.add_argument(
        "--reward_tokenizer_path",
        type=str,
        default="internlm/internlm2-1_8b",
        help="Reward模型对应tokenizer路径（本地路径或 HuggingFace hub id）",
    )
    parser.add_argument(
        "--from_resume",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否自动检测&续训（0=否，1=是）",
    )

    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="TinyLLM-GRPO", help="wandb项目名")
    args = parser.parse_args()
    checkpoint_dir = os.path.join(args.save_dir, "checkpoints")

    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        max_position_embeddings=args.max_seq_len + args.max_gen_len,
        use_moe=bool(args.use_moe),
    )
    ckp_data = (
        lm_checkpoint(lm_config, weight=args.save_weight, save_dir=checkpoint_dir)
        if args.from_resume == 1
        else None
    )

    # ========== 设置混合精度 ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    # CPU不支持autocast，使用nullcontext作为空操作
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb

        wandb_id = ckp_data.get("wandb_id") if ckp_data else None
        resume = "must" if wandb_id else None
        wandb_run_name = (
            f"TinyLLM-GRPO-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}"
        )
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    base_weight = "reason" if args.reasoning == 1 else "full_sft"

    model, tokenizer = init_model(
        lm_config, base_weight, save_dir=args.save_dir, device=args.device
    )
    # decoder-only 批量 generate 需要左 padding（与 PPO 对齐），
    # 保证 response 起点固定为输入序列长度。
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    ref_model, _ = init_model(lm_config, base_weight, save_dir=args.save_dir, device=args.device)
    ref_model = ref_model.eval().requires_grad_(False)

    reward_model = AutoModel.from_pretrained(
        args.reward_model_path, torch_dtype=torch.float16, trust_remote_code=True
    )
    reward_model = reward_model.to(args.device).eval().requires_grad_(False)
    reward_tokenizer = AutoTokenizer.from_pretrained(args.reward_tokenizer_path, trust_remote_code=True)
    # InternLM2 基座模型的 tokenizer 没有默认 chat_template，但 reward 模型打分需要它
    if not reward_tokenizer.chat_template:
        reward_tokenizer.chat_template = (
            "{% for message in messages %}"
            "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}"
            "{% endfor %}"
        )

    train_ds = RLAIFDataset(args.data_path, tokenizer, max_length=lm_config.max_position_embeddings)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    loader_for_count = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler)
    iters = len(loader_for_count)
    total_optimizer_steps = max(1, (iters // args.accumulation_steps) * args.epochs)
    scheduler = CosineAnnealingLR(
        optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10
    )

    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data["model"])
        optimizer.load_state_dict(ckp_data["optimizer"])
        scheduler.load_state_dict(ckp_data["scheduler"])
        start_epoch = ckp_data["epoch"]
        start_step = ckp_data.get("step", 0)

    if dist.is_initialized():
        model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
        model = DistributedDataParallel(model, device_ids=[local_rank])

    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)

        if epoch == start_epoch and start_step > 0:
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
            grpo_train_epoch(
                epoch,
                loader,
                len(loader) + start_step,
                ref_model,
                reward_model,
                reward_tokenizer,
                start_step,
                wandb,
            )
        else:
            loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                pin_memory=True,
                drop_last=False,
                shuffle=(train_sampler is None),
                num_workers=args.num_workers,
                sampler=train_sampler,
            )
            grpo_train_epoch(
                epoch,
                loader,
                len(loader),
                ref_model,
                reward_model,
                reward_tokenizer,
                0,
                wandb,
            )
