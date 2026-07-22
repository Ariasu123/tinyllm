<p align="center">
  <img src="assets/tinyllm-icon.png" alt="TinyLM 图标" width="160">
</p>

<h1 align="center">TinyLLM</h1>

<p align="center">
  <a href="README.md">English</a> | <b>中文</b>
</p>

一个从零实现并真实训练的中文小语言模型项目。核心 Transformer 使用 PyTorch 手写实现，完成了 **768 维 Dense 模型的 Pretrain → Full-SFT** 训练链路。

> 基于 [MiniMind](https://github.com/jingyaogong/minimind) 的学习与工程化复现；训练数据来自 MiniMind 开源数据集。

| 模型 | 硬件 | 数据 | 训练时间 |
|---|---|---|---|
| **54.47M 参数，hidden size 768** | **单卡 RTX 4090 24GB** | **127 万 Pretrain + 82.8 万 SFT** | **约 9 小时 25 分** |

## 项目特点

- 手写 RMSNorm、RoPE/YaRN、GQA、SwiGLU、KV Cache、权重共享与因果语言模型损失；兼容 Hugging Face `generate`。
- 支持 BF16/FP16、梯度累积、warmup + cosine 学习率、梯度裁剪、DDP、断点续训与 SwanLab 实验跟踪。
- 编写 SFT 清洗流程，过滤短回答、重复对话、低质量模板和 `reasoning_content`。

## 实际训练

### 模型与数据

| 项目 | 配置 |
|---|---|
| 模型 | 8 层，hidden size 768，FFN 2048，8 Q heads / 2 KV heads，6400 词表，Dense |
| 参数量 | 54,473,472（54.47M） |
| Pretrain 数据 | `pretrain_t2t_mini.jsonl`，约 127 万条 |
| SFT 数据 | `sft_t2t_mini_clean.jsonl`，约 82.8 万条 |
| 数据清洗 | 原始 SFT 约 90.6 万条；过滤短回复、低质量模板和重复样本后保留 82.8 万条，过滤约 8.6% |

### 训练配置与结果

| 阶段 | Pretrain | Full-SFT |
|---|---:|---:|
| 初始化 | 随机初始化 | `pretrain_768.pth` |
| Batch / 梯度累积 | 32 / 8（有效 batch 256） | 16 / 1 |
| 最大序列长度 | 512 | 768 |
| 学习率 / warmup | `5e-4` / 0.1 | `1e-5` / 0.1 |
| 精度 | BF16 | BF16 |
| 进度 | 1 epoch，39695 steps | 完成 Epoch 1 和 2 |
| Loss | 约 8.54 → 2.08 | Epoch 1：约 2.12 → 1.51；后续在 1.35–1.78 平台震荡 |
| 耗时 | 约 3 小时 40 分 | 约 5 小时 45 分 |

预训练 loss 稳定下降；单张 4090 的显存分配约 20GB，GPU 利用率大部分时间接近满载。

![768 维预训练曲线](assets/training/pretrain-768.png)

> **预训练收敛**：loss 从约 8.54 降至 2.08；学习率在 warmup 后平滑衰减，单轮训练约 220 分钟。

![单卡 4090 GPU 监控](assets/training/pretrain-768-gpu.png)

> **硬件占用**：训练主卡大部分时间接近满载，显存稳定在约 20GB。

![768 维 Full-SFT 曲线](assets/training/sft-768.png)

> **SFT 阶段**：第一轮 loss 明显下降；第二轮逐渐在 1.35–1.78 之间震荡，收益有限。

## Pretrain 与 Full-SFT 对比

以下为 `eval.py` 固定问题集的实际输出节选；`……` 表示为控制篇幅省略的原始内容，未人工改写。

**Pretrain：能生成连贯文本，但容易续写问题或出现事实错误。**

```text
👶：解释什么是机器学习
🤖：，并提供一个实际案例来说明它的应用。机器学习是一种人工智能的分支，通过从数据中自动学习和改进算法，使计算机能够自我学习和改进，从而实现自动化决策和预测。……

👶：推荐一些中国的美食
🤖：，介绍一下它们的历史和传统。
1. 麻辣烫：麻辣烫是四川省传统川菜，起源于四川省……
2. 炒饭：炒饭是四川省传统菜肴之一，起源于四川省……
```

**Full-SFT：回答边界、分段表达和任务相关性得到改善。**

```text
👶：解释什么是机器学习
🤖：机器学习（Machine Learning）是一种人工智能技术，它使计算机系统能够通过数据和经验来学习和改进。

机器学习的定义包括监督学习、无监督学习和强化学习。监督学习是指在已知输入和输出的情况下，使用统计方法或算法来训练模型，以提高其准确性和泛化能力。……

👶：推荐一些中国的美食
🤖：中国的美食种类丰富多样，涵盖了多种国内外美食。以下是一些受欢迎的美食：
1. 川菜：川菜以其麻辣鲜香、色香味俱全而著称，常常搭配辣椒和花椒，色香味俱全。
2. 粤菜：粤菜口味丰富，可以尝试麻辣、鲜美、酸甜等多种口味。
……
```

SFT 改善了回答格式和指令跟随，但当前 54M 小模型仍有重复生成、知识准确性和复杂代码能力不足的问题；后续优化重点是更高质量数据与系统化评测。

## 复现

安装依赖后下载 MiniMind 的 `pretrain_t2t_mini.jsonl` 与 `sft_t2t_mini.jsonl` 至 `dataset/`：

```bash
git clone https://github.com/Ariasu123/tinyllm.git && cd tinyllm
uv sync
huggingface-cli download jingyaogong/minimind_dataset pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl --repo-type dataset --local-dir dataset/
```

<details>
<summary>展开查看 768 维训练命令</summary>

```bash
# 清洗 SFT 数据
uv run python scripts/clean_sft_data.py --input dataset/sft_t2t_mini.jsonl --output dataset/sft_t2t_mini_clean.jsonl

# Pretrain
uv run python trainer/train_pretrain.py \
  --hidden_size 768 --num_hidden_layers 8 --max_seq_len 512 \
  --batch_size 32 --accumulation_steps 8 --learning_rate 5e-4 \
  --warmup_ratio 0.1 --epochs 1 \
  --data_path dataset/pretrain_t2t_mini.jsonl --from_weight none \
  --save_weight pretrain --device cuda:0 --dtype bfloat16 --use_wandb

# Full-SFT
uv run python trainer/train_full_sft.py \
  --hidden_size 768 --num_hidden_layers 8 --max_seq_len 768 \
  --batch_size 16 --accumulation_steps 1 --learning_rate 1e-5 \
  --warmup_ratio 0.1 --epochs 2 \
  --data_path dataset/sft_t2t_mini_clean.jsonl --from_weight pretrain \
  --save_weight full_sft --device cuda:0 --dtype bfloat16 --use_wandb

# 推理
uv run python eval.py --weight full_sft --hidden_size 768 --num_hidden_layers 8 --input_mode 1 --history 2 --device cuda:0
```

</details>

训练产物默认为 `out/pretrain_768.pth` 与 `out/full_sft_768.pth`；中断后可加 `--from_resume 1` 恢复训练状态。

## 工程说明

- [`model/model.py`](model/model.py)：模型核心实现。
- [`dataset/lm_dataset.py`](dataset/lm_dataset.py)：Pretrain、SFT 与偏好数据集。
- [`scripts/clean_sft_data.py`](scripts/clean_sft_data.py)：SFT 数据清洗。
- `uv run pytest -q`：22 项 CPU 冒烟测试，覆盖模型、数据集、LoRA 和推理入口。

仓库保留 LoRA、DPO、PPO、GRPO 的学习性实现，但未纳入本文的 768 维实训结果。

## 致谢

[MiniMind](https://github.com/jingyaogong/minimind) · [minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset) · [SwanLab](https://swanlab.cn)
