#!/usr/bin/env bash
# 基于 pretrain_768.pth 跑全参数 SFT（方案 A 配置）

set -e

cd "$(dirname "$0")/.."

uv run python trainer/train_full_sft.py \
  --hidden_size 768 \
  --num_hidden_layers 8 \
  --max_seq_len 768 \
  --batch_size 16 \
  --accumulation_steps 1 \
  --learning_rate 1e-5 \
  --epochs 2 \
  --data_path dataset/sft_t2t_mini_clean.jsonl \
  --from_weight pretrain \
  --save_weight full_sft_768 \
  --device cuda:1 \
  --dtype bfloat16 \
  --use_wandb \
  --wandb_project TinyLLM-Full-SFT "$@"
