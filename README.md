<p align="center">
  <img src="assets/tinyllm-icon.png" alt="TinyLM logo" width="160">
</p>

<h1 align="center">TinyLLM</h1>

<p align="center">
  <b>English</b> | <a href="README_zh.md">中文</a>
</p>

A Chinese small language model built and trained from scratch. Its core Transformer is implemented in native PyTorch, with a complete **768-dimension Dense Pretrain → Full-SFT** training pipeline.

> A learning-oriented, engineering-focused reproduction of [MiniMind](https://github.com/jingyaogong/minimind), trained on its open-source dataset.

| Model | Hardware | Data | Training time |
|---|---|---|---|
| **54.47M parameters, hidden size 768** | **Single RTX 4090 24GB** | **1.27M Pretrain + 0.828M SFT** | **~9h 25m** |

## Highlights

- Native implementations of RMSNorm, RoPE/YaRN, GQA, SwiGLU, KV cache, weight tying, and causal-LM loss; compatible with Hugging Face `generate`.
- Supports BF16/FP16, gradient accumulation, warmup + cosine scheduling, gradient clipping, DDP, checkpoint resumption, and SwanLab tracking.
- Includes an SFT data-cleaning pipeline for short responses, duplicate conversations, low-quality templates, and `reasoning_content`.

## Training Run

### Model and Data

| Item | Configuration |
|---|---|
| Model | 8 layers, hidden size 768, FFN 2048, 8 Q heads / 2 KV heads, 6400-token vocabulary, Dense |
| Parameters | 54,473,472 (54.47M) |
| Pretrain data | `pretrain_t2t_mini.jsonl`, ~1.27M samples |
| SFT data | `sft_t2t_mini_clean.jsonl`, ~0.828M samples |
| Cleaning | Started from ~0.906M SFT samples and retained ~0.828M after filtering short replies, low-quality templates, and duplicates (~8.6% filtered). |

### Configuration and Results

| Stage | Pretrain | Full-SFT |
|---|---:|---:|
| Initialization | Random initialization | `pretrain_768.pth` |
| Batch / Accumulation | 32 / 8 (effective batch 256) | 16 / 1 |
| Max sequence length | 512 | 768 |
| Learning rate / warmup | `5e-4` / 0.1 | `1e-5` / 0.1 |
| Precision | BF16 | BF16 |
| Progress | 1 epoch, 39695 steps | Epochs 1 and 2 completed |
| Loss | ~8.54 → 2.08 | Epoch 1: ~2.12 → 1.51; later plateaued at 1.35–1.78 |
| Duration | ~3h 40m | ~5h 45m |

Pretraining loss decreases steadily. The single RTX 4090 uses about 20GB of memory and remains close to full utilization for most of the run.

![768-dimension pretraining curves](assets/training/pretrain-768.png)

> **Pretraining convergence:** Loss drops from ~8.54 to 2.08, while the learning rate follows warmup and cosine decay over a ~220-minute epoch.

![Single-4090 GPU monitoring](assets/training/pretrain-768-gpu.png)

> **Hardware utilization:** The training GPU is close to full utilization for most of the run, with memory allocation around 20GB.

![768-dimension Full-SFT curves](assets/training/sft-768.png)

> **SFT stage:** Loss falls noticeably during the first epoch, then fluctuates between 1.35 and 1.78 in the second epoch, indicating diminishing returns.

## Pretrain vs. Full-SFT

Below are excerpts from the fixed prompts in `eval.py`. `……` marks omitted original text; the responses were not manually rewritten.

**Pretrain:** produces coherent text, but often continues the prompt or makes factual mistakes.

```text
👶：解释什么是机器学习
🤖：，并提供一个实际案例来说明它的应用。机器学习是一种人工智能的分支，通过从数据中自动学习和改进算法，使计算机能够自我学习和改进，从而实现自动化决策和预测。……

👶：推荐一些中国的美食
🤖：，介绍一下它们的历史和传统。
1. 麻辣烫：麻辣烫是四川省传统川菜，起源于四川省……
2. 炒饭：炒饭是四川省传统菜肴之一，起源于四川省……
```

**Full-SFT:** improves answer boundaries, structure, and task relevance.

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

SFT improves response format and instruction following, but this 54M model still repeats itself and lacks factual reliability and complex coding ability. Future work should focus on higher-quality data and systematic evaluation.

## Reproduction

Install dependencies, then download MiniMind's `pretrain_t2t_mini.jsonl` and `sft_t2t_mini.jsonl` to `dataset/`.

```bash
git clone https://github.com/Ariasu123/tinyllm.git && cd tinyllm
uv sync
huggingface-cli download jingyaogong/minimind_dataset pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl --repo-type dataset --local-dir dataset/
```

<details>
<summary>Expand for 768-dimension training commands</summary>

```bash
# Clean SFT data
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

# Inference
uv run python eval.py --weight full_sft --hidden_size 768 --num_hidden_layers 8 --input_mode 1 --history 2 --device cuda:0
```

</details>

Artifacts are saved to `out/pretrain_768.pth` and `out/full_sft_768.pth` by default; add `--from_resume 1` to resume an interrupted run.

## Engineering Notes

- [`model/model.py`](model/model.py): core model implementation.
- [`dataset/lm_dataset.py`](dataset/lm_dataset.py): pretraining, SFT, and preference datasets.
- [`scripts/clean_sft_data.py`](scripts/clean_sft_data.py): SFT data cleaning.
- `uv run pytest -q`: 22 CPU smoke tests cover the model, datasets, LoRA, and inference entry point.

The repository retains learning-oriented LoRA, DPO, PPO, and GRPO implementations; they are not included in the reported 768-dimension training results.

## Acknowledgements

[MiniMind](https://github.com/jingyaogong/minimind) · [minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset) · [SwanLab](https://swanlab.cn)
