"""
清洗 SFT 数据，用于提升 MiniMind/TinyLLM 全参数微调效果。

处理逻辑：
1. 丢弃 assistant 消息中的 reasoning_content 字段，避免模型学会输出内部思考过程；
2. 过滤过短的 assistant 回复；
3. 对重复的 conversation 做去重；
4. 过滤高频低质量闲聊模板（自我介绍、电影/书籍/天气重复问答）；
5. 输出清洗后的 jsonl，并打印统计信息。

用法：
    python scripts/clean_sft_data.py \
        --input dataset/sft_t2t_mini.jsonl \
        --output dataset/sft_t2t_mini_clean.jsonl
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="清洗 SFT 多轮对话数据")
    parser.add_argument("--input", required=True, help="原始 SFT jsonl 路径")
    parser.add_argument("--output", required=True, help="清洗后输出路径")
    parser.add_argument("--min_assistant_len", type=int, default=10, help="assistant 回复最小字符长度")
    parser.add_argument("--dedup", action="store_true", default=True, help="是否对 conversation 去重")
    return parser.parse_args()


def drop_reasoning_content(conversations):
    """删除 assistant 消息中的 reasoning_content 字段。"""
    cleaned = []
    for msg in conversations:
        msg = dict(msg)
        if msg.get("role") == "assistant":
            msg.pop("reasoning_content", None)
        cleaned.append(msg)
    return cleaned


def conversation_hash(conversations):
    """基于 user/assistant content 生成去重用的稳定哈希。"""
    text = ""
    for msg in conversations:
        if isinstance(msg, dict):
            text += f"{msg.get('role', '')}:{msg.get('content', '')}\n"
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def is_low_quality_chat(conversations):
    """过滤高频低质量闲聊模板。"""
    if not conversations:
        return True

    # 收集所有 user 问题和 assistant 回答
    user_texts = [m.get("content", "") for m in conversations if m.get("role") == "user"]
    assistant_texts = [m.get("content", "") for m in conversations if m.get("role") == "assistant"]

    if not user_texts or not assistant_texts:
        return True

    # 规则 1：所有 assistant 回复都过短
    if all(len(a) < 20 for a in assistant_texts):
        return True

    # 规则 2：重复出现"你是谁/来自哪里/谁开发"类问题
    identity_patterns = [
        r"你的真实来源",
        r"你由谁开发",
        r"你究竟.*模型",
        r"你的真实身份",
        r"你来自哪里",
        r"你是谁",
        r".*开发者.*谁",
    ]
    identity_count = sum(
        1 for q in user_texts
        if any(re.search(p, q) for p in identity_patterns)
    )
    if identity_count >= 2:
        return True

    # 规则 3：大量重复同一类闲聊问题（如连续问电影/书籍/天气）
    chat_patterns = [
        r"最近有没有看过.*电影",
        r"最近有没有.*好书",
        r"最近有没有.*好剧",
        r"今天.*天气",
        r"你最近.*忙什么",
        r"你今天.*怎么样",
    ]
    chat_count = sum(
        1 for q in user_texts
        if any(re.search(p, q) for p in chat_patterns)
    )
    if chat_count >= 3:
        return True

    # 规则 4：assistant 回复出现大量重复套话
    repetitive_phrases = [
        "我作为AI模型",
        "我无法实际",
        "我没有个人经历",
        "我没有情感",
        "我不能真正",
    ]
    repetitive_count = sum(
        1 for a in assistant_texts
        if any(p in a for p in repetitive_phrases)
    )
    if repetitive_count >= 2:
        return True

    return False


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    kept = 0
    dropped_reasoning = 0
    dropped_short = 0
    dropped_low_quality = 0
    dropped_dup = 0
    seen_hashes = set()
    role_counter = Counter()

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1

            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue

            conversations = sample.get("conversations", [])
            if not conversations:
                continue

            # 1. 去掉 reasoning_content
            had_reasoning = any(
                "reasoning_content" in m for m in conversations
            )
            if had_reasoning:
                dropped_reasoning += 1
            conversations = drop_reasoning_content(conversations)

            # 2. 过滤 assistant 回复过短
            assistant_contents = [
                m.get("content", "") for m in conversations if m.get("role") == "assistant"
            ]
            if not assistant_contents:
                continue
            if any(len(a) < args.min_assistant_len for a in assistant_contents):
                dropped_short += 1
                continue

            # 3. 过滤低质量闲聊模板
            if is_low_quality_chat(conversations):
                dropped_low_quality += 1
                continue

            # 4. 去重
            if args.dedup:
                h = conversation_hash(conversations)
                if h in seen_hashes:
                    dropped_dup += 1
                    continue
                seen_hashes.add(h)

            # 统计角色分布
            for m in conversations:
                role_counter[m.get("role", "unknown")] += 1

            # 输出
            fout.write(json.dumps({"conversations": conversations}, ensure_ascii=False) + "\n")
            kept += 1

    print("=" * 60)
    print(f"输入样本数: {total}")
    print(f"保留样本数: {kept}")
    print(f"丢弃样本数: {total - kept}")
    print(f"  - 含 reasoning_content: {dropped_reasoning}")
    print(f"  - assistant 回复过短: {dropped_short}")
    print(f"  - 低质量闲聊模板: {dropped_low_quality}")
    print(f"  - 重复 conversation: {dropped_dup}")
    print(f"保留率: {kept / total * 100:.2f}%")
    print("=" * 60)
    print("角色分布:")
    for role, count in role_counter.most_common():
        print(f"  {role}: {count}")
    print(f"输出文件: {output_path}")


if __name__ == "__main__":
    main()
