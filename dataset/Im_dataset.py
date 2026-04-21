import os

import torch
from datasets import load_dataset
from torch.utils.data import Dataset

# 禁用 Hugging Face tokenizer 的多线程提示，避免训练时反复打印警告。
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        # self.samples 不是 Python 里的 list，而是 Hugging Face 的 Dataset 对象。
        # 它底层通常会把 json 数据整理成按“列”存储的表结构（常见是 Arrow 格式），
        # 这样做的好处是：
        # 1. 不用把所有样本都立刻转成 Python 对象塞进内存；
        # 2. 支持高效的按行索引、按列访问、切片和缓存；
        # 3. 数据量大时，通常也比纯 list[dict] 更省内存、更快。

        # 当你写 self.samples[index] 时，本质上是在向 Dataset 对象取“第 index 行”。
        # 取出来的一行通常会被转成一个 Python dict，例如：
        # {"text": "今天天气很好"}
        #
        # split="train" 的意思是：直接取出名为 train 的那一份数据，
        # 所以 self.samples 的类型通常是 datasets.Dataset，而不是 DatasetDict。
        self.samples = load_dataset("json", data_files=data_path, split="train")

    def __len__(self):
        # len(self.samples) 调用的是 Hugging Face Dataset 的长度方法，
        # 返回的是底层表里一共有多少行样本。
        return len(self.samples)

    def __getitem__(self, index):
        # 这里按行取出一条样本。
        # 注意：sample 不是一整列数据，也不是 token 序列，
        # 而是“第 index 条记录”对应的一个字典。
        # 如果你的 json 每行长这样：
        # {"text": "hello world"}
        # 那么 sample 大概率就是：
        # {"text": "hello world"}
        sample = self.samples[index]

        # Step 1：tokenize 原始文本，留出首尾各 1 个 token 的位置给 BOS/EOS
        tokens = self.tokenizer(
            str(sample["text"]),
            add_special_tokens=False,
            max_length=self.max_length - 2,  # 预留 BOS + EOS 的位置
            truncation=True, # 超过最大长度切割
        ).input_ids

        # Step 2：拼接 BOS + token序列 + EOS，构成完整序列
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]

        # Step 3：右侧用 PAD 补齐到 max_length，保证 batch 内等长
        input_ids = tokens + [self.tokenizer.pad_token_id] * (
            self.max_length - len(tokens)
        )
        input_ids = torch.tensor(input_ids, dtype=torch.long)

        # Step 4：labels 与 input_ids 完全相同，但 PAD 位置置 -100，
        # CrossEntropyLoss 会自动忽略 -100，不计入 loss
        labels = input_ids.clone()
        labels[input_ids == self.tokenizer.pad_token_id] = -100

        # ！修正：返回 attention_mask，使 attention 层能屏蔽 padding token
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        return input_ids, labels, attention_mask
