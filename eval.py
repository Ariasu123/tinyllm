import argparse
import os
import sys
import warnings

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from model.model import MindCausalLM, MindConfig
from model.model_lora import apply_lora, load_lora
from trainer.trainer_utils import setup_seed

warnings.filterwarnings("ignore")

# 项目根目录（eval.py 所在目录），权重路径统一基于它解析，
# 避免依赖运行时 cwd（clone 后在任意目录执行都能找到 out/）。
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def resolve_save_dir(save_dir):
    """相对路径的 save_dir 锚定到项目根目录，绝对路径原样返回。"""
    if os.path.isabs(save_dir):
        return save_dir
    return os.path.join(PROJECT_ROOT, save_dir)


def safe_input(prompt):
    """以 UTF-8 读取 stdin，避免终端 locale 非 UTF-8 时中文输入解码失败。"""
    sys.stdout.write(prompt)
    sys.stdout.flush()
    try:
        line = sys.stdin.buffer.readline()
    except AttributeError:
        # 某些 mock / 测试环境没有 buffer，回退到普通 input
        return input()
    return line.decode("utf-8", errors="replace").rstrip("\n")


def init_model(args):
    """
    根据命令行参数初始化 tokenizer 和模型。

    这里兼容两种加载方式：
    1. `load_from` 指向项目内 `model` 目录时，按本仓库自定义的 MindCausalLM 结构创建模型，
       再加载本地训练得到的 `.pth` 权重；
    2. `load_from` 指向其他 Hugging Face 模型路径时，直接按 transformers 标准方式加载。
    """
    # tokenizer 始终从 `load_from` 指定的位置读取，确保推理时分词方式与训练时一致。
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if "model" in args.load_from:
        save_dir = resolve_save_dir(args.save_dir)
        # 优先使用训练时保存的完整结构配置（save_dir/config.json），
        # 避免训练时改了其他结构参数导致 strict=True 加载失败；
        # 命令行参数仍可覆盖其中三项。
        config_path = os.path.join(save_dir, "config.json")
        if os.path.exists(config_path):
            config = MindConfig.from_pretrained(save_dir)
            config.hidden_size = args.hidden_size
            config.num_hidden_layers = args.num_hidden_layers
            config.use_moe = bool(args.use_moe)
            config.inference_rope_scaling = args.inference_rope_scaling
        else:
            # 无 config.json 时退化为仅按命令行参数重建结构。
            config = MindConfig(
                hidden_size=args.hidden_size,
                num_hidden_layers=args.num_hidden_layers,
                use_moe=bool(args.use_moe),
                inference_rope_scaling=args.inference_rope_scaling,
            )
        model = MindCausalLM(config)
        # MoE 模型和普通模型的权重文件命名不同，用后缀区分。
        moe_suffix = "_moe" if hasattr(args, "use_moe") and args.use_moe else ""
        ckp = os.path.join(save_dir, f"{args.weight}_{args.hidden_size}{moe_suffix}.pth")
        model.load_state_dict(
            torch.load(ckp, map_location=args.device), strict=True
        )  # ！修正：原strict=False会静默忽略丢失/多余的权重键

        # 如果指定了 LoRA 权重，则在底座模型之上再叠加 LoRA 参数。
        if args.lora_weight != "None":
            apply_lora(model)
            load_lora(
                model,
                os.path.join(save_dir, "lora", f"{args.lora_weight}_{args.hidden_size}.pth"),
            )
    else:
        # 直接加载 Hugging Face 格式模型，适合外部模型或已导出的标准模型。
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    print(f"TinyLLM模型参数: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M(illion)")
    return model.eval().to(args.device), tokenizer


def main():
    """执行推理/对话主流程。"""
    parser = argparse.ArgumentParser(description="TinyLLM模型推理与对话")
    parser.add_argument(
        "--load_from",
        default="model",
        type=str,
        help="模型加载路径（model=原生torch权重，其他路径=transformers格式）",
    )
    parser.add_argument(
        "--save_dir",
        default="out",
        type=str,
        help="模型权重目录（相对路径锚定到项目根目录，默认 项目根/out）",
    )
    parser.add_argument(
        "--weight",
        default="full_sft",
        type=str,
        help="权重名称前缀（pretrain, full_sft, dpo, ppo_actor, grpo）",
    )
    parser.add_argument(
        "--lora_weight",
        default="None",
        type=str,
        help="LoRA权重名称（None表示不使用，可选：lora_identity, lora_medical）",
    )
    parser.add_argument(
        "--hidden_size",
        default=512,
        type=int,
        help="隐藏层维度（512=Small-26M, 640=MoE-145M, 768=Base-104M）",
    )
    parser.add_argument(
        "--num_hidden_layers",
        default=8,
        type=int,
        help="隐藏层数量（Small/MoE=8, Base=16）",
    )
    parser.add_argument(
        "--use_moe",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否使用MoE架构（0=否，1=是）",
    )
    parser.add_argument(
        "--inference_rope_scaling",
        default=False,
        action="store_true",
        help="启用RoPE位置编码外推（YaRN，16倍，仅解决位置编码问题）",
    )
    parser.add_argument(
        "--max_new_tokens",
        default=1024,
        type=int,
        help="最大生成长度（默认1024；训练上下文只有512/1024，超出部分并非模型实际长文本能力）",
    )
    parser.add_argument(
        "--temperature",
        default=0.85,
        type=float,
        help="生成温度，控制随机性（0-1，越大越随机）",
    )
    parser.add_argument("--top_p", default=0.85, type=float, help="nucleus采样阈值（0-1）")
    parser.add_argument(
        "--history",
        default=0,
        type=int,
        help="携带历史对话轮数（需为偶数，0表示不携带历史）",
    )
    parser.add_argument(
        "--input_mode",
        default=None,
        type=int,
        choices=[0, 1],
        help="输入模式（0=自动测试/单轮，1=手动输入/多轮；默认None时交互询问）",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        type=str,
        help="单条 prompt（提供时直接生成回复并退出，避免交互式 input 在无头环境报错）",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        type=str,
        help="运行设备",
    )
    args = parser.parse_args()

    # 自动测试模式下会依次跑一组固定问题，方便快速验证模型是否能正常生成。
    prompts = [
        "你有什么特长？",
        "为什么天空是蓝色的",
        "请用Python写一个计算斐波那契数列的函数",
        '解释一下"光合作用"的基本过程',
        "如果明天下雨，我应该如何出门",
        "比较一下猫和狗作为宠物的优缺点",
        "解释什么是机器学习",
        "推荐一些中国的美食",
    ]

    # `conversation` 用来保存多轮对话历史；
    # `init_model` 负责准备模型和 tokenizer；
    # `input_mode` 决定是跑预设问题，还是进入手动对话。
    conversation = []
    model, tokenizer = init_model(args)

    # 如果显式提供了 --prompt，直接走单条生成模式，避免无头环境下的 input() EOFError
    if args.prompt is not None:
        input_mode = 2
    elif args.input_mode is not None:
        input_mode = args.input_mode
    else:
        input_mode = int(safe_input("[0] 自动测试\n[1] 手动输入\n"))

    # streamer 会在生成过程中把新 token 实时打印出来，形成“边生成边显示”的交互体验。
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    # 自动模式: 遍历预设 prompts
    # 手动模式: 持续读取用户输入，直到输入空字符串为止
    # prompt 模式: 只处理单条 --prompt
    if input_mode == 2:
        prompt_iter = [args.prompt]
    elif input_mode == 0:
        prompt_iter = prompts
    else:
        prompt_iter = iter(lambda: safe_input("👶: "), "")
    for prompt in prompt_iter:
        # 每轮生成前固定随机种子，保证在相同参数下更容易复现输出。
        setup_seed(2026)  # or setup_seed(random.randint(0, 2048))
        if input_mode == 0:
            print(f"👶: {prompt}")

        # 如果启用了历史轮数，只保留最近若干轮对话，避免上下文无限增长。
        conversation = conversation[-args.history :] if args.history else []
        conversation.append({"role": "user", "content": prompt})

        # 构造 chat template 所需参数。
        # 对指令微调/对话模型，会把历史消息拼成聊天格式；
        # 对 pretrain 权重，则直接走最简单的纯文本输入。
        templates = {
            "conversation": conversation,
            "tokenize": False,
            "add_generation_prompt": True,
        }

        # 非 pretrain 权重: 用 tokenizer 内置模板组织成对话输入
        # pretrain 权重: 直接在用户 prompt 前拼接 BOS
        inputs = (
            tokenizer.apply_chat_template(**templates)
            if args.weight != "pretrain"
            else (tokenizer.bos_token + prompt)
        )

        # 文本转成模型可接收的张量，并移动到目标设备。
        inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(args.device)

        print("🤖️: ", end="")

        # 调用 generate 执行自回归生成。
        # 这里传入 attention_mask、采样参数、终止 token 等信息，
        # 由模型逐步预测下一个 token，直到达到停止条件。
        generated_ids = model.generate(
            inputs=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            streamer=streamer,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            top_p=args.top_p,
            temperature=args.temperature,
            repetition_penalty=1.0,
        )

        # `generated_ids` 包含“输入 prompt + 新生成内容”，
        # 因此这里只截取输入长度之后的部分，得到纯回复文本。
        response = tokenizer.decode(
            generated_ids[0][len(inputs["input_ids"][0]) :], skip_special_tokens=True
        )

        # 把模型回复追加回历史记录，供下一轮多轮对话继续使用。
        conversation.append({"role": "assistant", "content": response})
        print("\n\n")


if __name__ == "__main__":
    main()
