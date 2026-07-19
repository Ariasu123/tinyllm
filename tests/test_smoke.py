"""CPU 冒烟测试：验证模型、数据集、LoRA、推理入口的基本可用性。

不做真实训练，只用极小配置确认所有代码路径能跑通，
防止「clone 下来 import 就报错」这类问题再次出现。
"""

import json
import math
import os
import subprocess
import sys

import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from model.model import MindCausalLM, MindConfig  # noqa: E402


def tiny_config(**overrides):
    """极小配置，CPU 上秒级前向。"""
    kwargs = dict(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=128,
        flash_attention=False,  # CPU 上用标准注意力路径
    )
    kwargs.update(overrides)
    return MindConfig(**kwargs)


def make_batch(config, batch=2, seq_len=16):
    input_ids = torch.randint(0, config.vocab_size, (batch, seq_len))
    labels = input_ids.clone()
    return input_ids, labels


class TestModel:
    def test_dense_forward_backward(self):
        model = MindCausalLM(tiny_config())
        input_ids, labels = make_batch(model.config)
        out = model(input_ids=input_ids, labels=labels)
        assert torch.isfinite(out.loss)
        out.loss.backward()
        assert any(p.grad is not None for p in model.parameters())

    def test_moe_forward_backward(self):
        model = MindCausalLM(tiny_config(use_moe=True, num_experts=2))
        input_ids, labels = make_batch(model.config)
        out = model(input_ids=input_ids, labels=labels)
        assert torch.isfinite(out.loss)
        # MoE 的负载均衡辅助损失应当存在且有限
        assert out.aux_loss is not None and math.isfinite(out.aux_loss.detach())
        (out.loss + out.aux_loss).backward()

    def test_moe_experts_actually_used(self):
        """回归测试：expert 输出必须真正写回（曾因 index_add 非原地导致 FFN 恒输出 0）。"""
        from model.model import MOEFeedForward

        ffn = MOEFeedForward(tiny_config(use_moe=True, num_experts=2))
        ffn.eval()
        x = torch.randn(2, 4, 64)
        y = ffn(x)
        assert y.abs().sum() > 0

    def test_save_load_roundtrip(self, tmp_path):
        config = tiny_config()
        model = MindCausalLM(config)
        ckp = tmp_path / "w.pth"
        torch.save({k: v.half() for k, v in model.state_dict().items()}, ckp)

        model2 = MindCausalLM(config)
        model2.load_state_dict(torch.load(ckp, map_location="cpu"), strict=True)

    def test_yarn_scaling(self):
        config = tiny_config(inference_rope_scaling=True)
        model = MindCausalLM(config)
        input_ids, _ = make_batch(model.config, seq_len=32)
        out = model(input_ids=input_ids, labels=input_ids.clone())
        assert torch.isfinite(out.logits).all()


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.path.join(PROJECT_ROOT, "model"))


class TestTokenizerAndDataset:
    def test_chat_template(self, tokenizer):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}],
            tokenize=False,
            add_generation_prompt=False,
        )
        assert "<|im_start|>assistant\n" in text
        # SFTDataset.generate_labels 依赖 bos_id 序列能在 token 流中匹配
        bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
        ids = tokenizer(text, add_special_tokens=False).input_ids
        joined = ",".join(map(str, ids))
        assert ",".join(map(str, bos_id)) in joined

    def test_sft_dataset(self, tokenizer, tmp_path):
        from dataset.lm_dataset import SFTDataset

        sample = {
            "conversations": [
                {"role": "user", "content": "你是谁"},
                {"role": "assistant", "content": "我是 TinyLLM。"},
            ]
        }
        jsonl = tmp_path / "sft.jsonl"
        jsonl.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")

        ds = SFTDataset(str(jsonl), tokenizer, max_length=128)
        input_ids, labels, attention_mask = ds[0]
        assert input_ids.shape == labels.shape == attention_mask.shape == (128,)
        # assistant 回复部分必须有有效 label
        assert (labels != -100).any()


class TestLoRA:
    def test_lora_roundtrip(self, tmp_path):
        from model.model_lora import apply_lora, load_lora, save_lora

        model = MindCausalLM(tiny_config())
        apply_lora(model, rank=4)
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        assert trainable and all("lora" in n for n in trainable)

        ckp = tmp_path / "lora" / "lora_test_64.pth"
        save_lora(model, str(ckp))

        model2 = MindCausalLM(tiny_config())
        apply_lora(model2, rank=4)
        load_lora(model2, str(ckp))
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), model2.named_parameters()):
            if "lora" in n1:
                assert n1 == n2 and torch.equal(p1, p2)

    def test_lora_forward(self):
        from model.model_lora import apply_lora

        model = MindCausalLM(tiny_config())
        apply_lora(model, rank=4)
        input_ids, labels = make_batch(model.config)
        out = model(input_ids=input_ids, labels=labels)
        assert torch.isfinite(out.loss)


class TestTrainerScripts:
    """所有训练脚本至少要能编译、且默认路径不再含 '../'。"""

    @pytest.mark.parametrize(
        "script",
        [
            "train_pretrain.py",
            "train_full_sft.py",
            "train_lora.py",
            "train_dpo.py",
            "train_ppo.py",
            "train_grpo.py",
            "trainer_utils.py",
        ],
    )
    def test_compile(self, script):
        import py_compile

        py_compile.compile(os.path.join(PROJECT_ROOT, "trainer", script), doraise=True)

    @pytest.mark.parametrize(
        "script",
        [
            "train_full_sft.py",
            "train_lora.py",
            "train_dpo.py",
            "train_ppo.py",
            "train_grpo.py",
        ],
    )
    def test_no_relative_parent_paths(self, script):
        text = open(os.path.join(PROJECT_ROOT, "trainer", script), encoding="utf-8").read()
        assert '"../' not in text and "'../" not in text


class TestEvalEntry:
    def test_eval_noninteractive(self, tmp_path):
        """用随机极小权重跑 eval.py 自动模式，验证推理入口端到端可用。"""
        config = tiny_config()
        model = MindCausalLM(config)
        torch.save(
            {k: v.half() for k, v in model.state_dict().items()},
            tmp_path / "pretrain_64.pth",
        )

        env = os.environ.copy()
        env["PYTHONPATH"] = PROJECT_ROOT
        result = subprocess.run(
            [
                sys.executable,
                os.path.join(PROJECT_ROOT, "eval.py"),
                "--save_dir",
                str(tmp_path),
                "--weight",
                "pretrain",
                "--hidden_size",
                "64",
                "--num_hidden_layers",
                "2",
                "--input_mode",
                "0",
                "--max_new_tokens",
                "4",
                "--device",
                "cpu",
            ],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=PROJECT_ROOT,
            env=env,
        )
        assert result.returncode == 0, result.stderr[-2000:]
        assert "🤖" in result.stdout
