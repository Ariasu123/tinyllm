"""将 wenbopan/Chinese-dpo-pairs 转换为 TinyLLM DPO 所需的 jsonl 格式。"""

import json

import pandas as pd
from transformers import AutoTokenizer


def build_messages(system: str, prompt: str, answer: str):
    """按 TinyLLM 的 chat_template 构造对话列表。"""
    messages = []
    if system and str(system).strip():
        messages.append({"role": "system", "content": str(system).strip()})
    messages.append({"role": "user", "content": str(prompt).strip()})
    messages.append({"role": "assistant", "content": str(answer).strip()})
    return messages


def main():
    tokenizer = AutoTokenizer.from_pretrained("model")

    df = pd.read_parquet("dataset/chinese_dpo_pairs/train/train-00000-of-00001.parquet")

    out_path = "dataset/dpo_zh.jsonl"
    max_length = 1024
    kept = 0
    skipped = 0

    with open(out_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            system = row.get("system", "") or ""
            prompt = row.get("prompt", "")
            chosen = row.get("chosen", "")
            rejected = row.get("rejected", "")

            # 跳过空字段
            if not str(prompt).strip() or not str(chosen).strip() or not str(rejected).strip():
                skipped += 1
                continue

            chosen_msgs = build_messages(system, prompt, chosen)
            rejected_msgs = build_messages(system, prompt, rejected)

            # 用 tokenizer 检查长度，截断严重的样本直接跳过
            chosen_text = tokenizer.apply_chat_template(
                chosen_msgs, tokenize=False, add_generation_prompt=False
            )
            rejected_text = tokenizer.apply_chat_template(
                rejected_msgs, tokenize=False, add_generation_prompt=False
            )
            chosen_len = len(tokenizer(chosen_text).input_ids)
            rejected_len = len(tokenizer(rejected_text).input_ids)
            if chosen_len > max_length or rejected_len > max_length:
                skipped += 1
                continue

            sample = {"chosen": chosen_msgs, "rejected": rejected_msgs}
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            kept += 1

    print(f"转换完成：保留 {kept} 条，跳过 {skipped} 条，写入 {out_path}")


if __name__ == "__main__":
    main()
