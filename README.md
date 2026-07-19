# TinyLLM

从零实现的小型中文 LLM：不依赖 transformers 建模代码，手写 Transformer 全套组件（RMSNorm / RoPE+YaRN / GQA / SwiGLU / MoE），并实现 **Pretrain → Full-SFT → LoRA → DPO → PPO → GRPO** 完整训练链路。

> 本项目是学习 [MiniMind](https://github.com/jingyaogong/minimind)（Apache-2.0）后的复现与改造版本，训练数据同样来自 MiniMind 开源数据集，感谢原作者 @jingyaogong。

## 特性

- **模型（`model/model.py`，约 700 行纯 PyTorch）**
  - RMSNorm、RoPE 位置编码（支持 YaRN 外推，含 mscale 温度补偿）
  - GQA 分组查询注意力（默认 8 Q 头 / 2 KV 头）、Flash Attention（可回退标准实现）
  - 可选 MoE：top-k 路由 + Switch 式负载均衡辅助损失
  - 兼容 `transformers` 的 `PreTrainedModel` / `generate` 生态
- **训练（`trainer/`）**
  - 预训练 / 全量 SFT / LoRA（`model/model_lora.py`，冻结主干只训低秩分支）
  - RLHF 全家桶：DPO、PPO（Actor-Critic + GAE）、GRPO
  - 混合精度（AMP）、梯度累积、余弦学习率、DDP 多卡、断点续训
  - [SwanLab](https://swanlab.cn) 实验跟踪（`--use_wandb` 开启）
- **工程化**
  - `uv` 一键装环境；`pytest` 冒烟测试 22 项；`ruff` 统一代码风格
  - 所有脚本路径均锚定项目根目录，clone 后在任意目录执行都可运行

## 项目结构

```
tinyllm/
├── model/                  # 模型与分词器
│   ├── model.py            #   MindConfig / MindCausalLM（全部建模代码）
│   ├── model_lora.py       #   LoRA 注入 / 保存 / 加载
│   └── tokenizer*.json     #   6400 词表分词器（含 chat_template）
├── dataset/lm_dataset.py   # Pretrain / SFT / DPO / RLAIF 数据集
├── trainer/                # 6 个训练脚本 + trainer_utils.py
├── eval.py                 # 推理对话入口
└── tests/                  # CPU 冒烟测试
```

默认模型规模：`hidden_size=512, num_hidden_layers=8` ≈ **26M 参数**。

## 环境安装

```bash
git clone <your-repo-url> && cd tinyllm
uv sync                      # 安装全部依赖（pyproject.toml 锁定 transformers 4.x）
uv run python -c "import torch; print(torch.cuda.is_available())"   # 4090 机器上应输出 True
```

> PyPI 的 Linux x86_64 torch wheel 自带 CUDA，无需额外指定源；如需特定 CUDA 版本可自行调整。
> （可选）实验跟踪：`uv run swanlab login`

## 数据准备

训练数据来自 MiniMind 开源数据集（[ModelScope](https://www.modelscope.cn/datasets/gongjy/minimind_dataset) | [HuggingFace](https://huggingface.co/datasets/jingyaogong/minimind_dataset)），下载后放到 `dataset/` 目录：

| 训练脚本 | 默认数据文件 | 说明 |
|---|---|---|
| `train_pretrain.py` | `pretrain_t2t_mini.jsonl`（约 1.2GB） | 轻量预训练语料 |
| `train_full_sft.py` | `sft_mini_512.jsonl` | 指令微调对话 |
| `train_lora.py` | `lora_identity.jsonl` | 自我认知 LoRA |
| `train_dpo.py` | `dpo.jsonl`（约 53MB） | 偏好对 |
| `train_ppo.py` / `train_grpo.py` | `rlaif-mini.jsonl` | RL prompt 集 |

```bash
# 示例（HuggingFace，按需下载单个文件）
huggingface-cli download jingyaogong/minimind_dataset pretrain_t2t_mini.jsonl \
    --repo-type dataset --local-dir dataset/
```

> 数据集仓库更新后文件名可能有变化（如 `rlaif.jsonl`），下载后用 `--data_path` 指定实际路径即可。

## 训练全流程

所有命令在项目根目录执行（脚本内部已锚定项目根，也支持 `torchrun --nproc_per_node N` 多卡）：

```bash
# 1. 预训练（产出 out/pretrain_512.pth）
uv run python trainer/train_pretrain.py

# 2. 全量 SFT（基于 pretrain，产出 out/full_sft_512.pth）
uv run python trainer/train_full_sft.py

# 3. LoRA 微调（可选，基于 full_sft，产出 out/lora/lora_identity_512.pth）
uv run python trainer/train_lora.py

# 4. DPO 偏好对齐（可选，基于 full_sft，产出 out/dpo_512.pth）
uv run python trainer/train_dpo.py

# 5. PPO / GRPO（可选，基于 full_sft，需要 reward 模型）
uv run python trainer/train_ppo.py     # 产出 out/ppo_actor_512.pth
uv run python trainer/train_grpo.py    # 产出 out/grpo_512.pth
```

单卡 4090（24GB）可直接跑 26M 默认配置；显存不足时优先调小 `--batch_size` 和 `--max_seq_len`。
PPO/GRPO 默认使用 `internlm/internlm2-1_8b-reward` 作为奖励模型，首次运行会自动从 HuggingFace 下载（约 3.6GB），也可提前 `huggingface-cli download internlm/internlm2-1_8b-reward`。

常用参数（各脚本略有差异，以 `--help` 为准）：

| 参数 | 说明 |
|---|---|
| `--hidden_size` / `--num_hidden_layers` | 模型规模（默认 512 / 8） |
| `--use_moe 1` | 启用 MoE 架构（权重文件名自动加 `_moe` 后缀） |
| `--from_weight` | 基于哪个权重继续训练（none 表示从头） |
| `--from_resume 1` | 自动检测 `out/checkpoints/` 断点续训 |
| `--use_wandb` | 开启 SwanLab 实验跟踪 |
| `--save_dir` | 权重输出目录（默认 `项目根/out`） |

## 推理对话

```bash
# 自动测试模式（跑一组预设问题）
uv run python eval.py --weight full_sft --input_mode 0

# 手动多轮对话
uv run python eval.py --weight full_sft --input_mode 1 --history 2

# 叠加 LoRA 权重
uv run python eval.py --weight full_sft --lora_weight lora_identity

# 长文本外推（YaRN）
uv run python eval.py --weight full_sft --inference_rope_scaling
```

## 权重命名规则

- 权重：`{save_dir}/{weight}_{hidden_size}[_moe].pth`（如 `out/full_sft_512.pth`）
- LoRA：`{save_dir}/lora/{lora_name}_{hidden_size}.pth`
- 断点：`{save_dir}/checkpoints/*_resume.pth`
- 每次训练结束同时保存 `config.json` 到 `save_dir`，`eval.py` 会优先读取它还原模型结构

## 测试与开发

```bash
uv run pytest        # 22 项 CPU 冒烟测试（模型/数据集/LoRA/eval 端到端）
uv run ruff check .  # lint
uv run ruff format . # 格式化
```

## 致谢

- [MiniMind](https://github.com/jingyaogong/minimind)：本项目的主要学习与参考对象（Apache-2.0）
- 训练数据：[minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset)
- 奖励模型：[internlm2-1_8b-reward](https://huggingface.co/internlm/internlm2-1_8b-reward)
