from transformers import PretrainedConfig


class MindConfig(PretrainedConfig):
    model_type = "mind"

    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        # ############ MoE ############
        use_moe: bool = False,
        num_experts: int = 4,
        num_experts_per_tok: int = 1,
        moe_intermediate_size: int = None,
        router_aux_loss_coef: float = 5e-4,
        # Backward-compatible fields kept for older checkpoints/scripts.
        n_routed_experts=None,
        n_shared_experts: int = 1,
        scoring_func: str = "softmax",
        aux_loss_alpha: float = 0.01,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention
        self.use_moe = use_moe
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = (
            moe_intermediate_size if moe_intermediate_size is not None else self.intermediate_size
        )
        self.router_aux_loss_coef = router_aux_loss_coef
        self.n_routed_experts = n_routed_experts if n_routed_experts is not None else num_experts
        self.n_shared_experts = n_shared_experts
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_alpha = aux_loss_alpha
        self.scoring_func = scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )


import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_outputs import CausalLMOutputWithPast


# 实现RmsNorm
# 继承nn.Module
class RmsNorm(nn.Module):
    # __init__方法中定义参数eps
    def __init__(self, dim: int, eps: float = 1e-05):
        super().__init__()
        self.eps = eps
        self.dim = dim
        self.weight = nn.Parameter(torch.ones(dim))

    # forward方法中实现RmsNorm的计算逻辑
    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)


# 计算Yarn下的cos,sin表
def precompute_freqs(
    dim: int,
    end: int = int(32 * 1024),
    rope_base=1e6,
    rope_scaling: dict | None = None,
):
    # 1.初始化Rope标准频率
    freqs, attn_factor = (
        1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)),
        1.0,
    )

    # 2.如果启用Yarn的Rope缩放
    if rope_scaling is not None:
        # 从字典中提取超参数
        # orig_max: 模型训练的原始最大长度
        # factor: 扩展的倍数
        # beta_fast: 高频边界 不缩放
        # beta_slow: 低频边界 按照factor缩放
        # attn_factor: 注意力温度补偿因子
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0),
            rope_scaling.get("beta_slow", 1.0),
            rope_scaling.get("attention_factor", 1.0),
        )

        # 3.当推断长度大于原始训练长度时，进行频率缩放
        if end / orig_max > 1.0:
            # 用波长比例b 求解维度索引i
            def inv_dim(b):
                return (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))

            # 4.计算高频和低频边界对应的维度索引
            low = max(math.floor(inv_dim(beta_fast)), 0)
            high = min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)

            # 5.计算混合因子ramp
            ramp = torch.clamp(
                (torch.arange(dim // 2, device=freqs.device).float() - low)
                / max(high - low, 0.001),
                0,
                1,
            )
            # 6.根据ramp计算最终频率
            freqs = freqs * (1 - ramp + ramp / factor)

            # 6.5 YaRN 温度补偿 mscale（对齐 HF LlamaYarnScaledRotaryEmbedding 的语义）：
            # 频率插值拉长上下文后，注意力 logits 的尺度会变小，需要乘一个 mscale 补偿。
            # HF 在启用 yarn 时的默认取值为 mscale = 0.1 * log(factor) + 1.0。
            # 这里 inv_freq（freqs）保持不变，仅在最下方生成 cos/sin 表时统一乘以 attn_factor。
            attn_factor = 0.1 * math.log(factor) + 1.0

    # 7.生成位置索引
    t = torch.arange(end, device=freqs.device)

    # 8.计算sin和cos表
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin


# 应用Rope位置编码
def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    # 代替复数乘积
    def rotate_half(x):
        return torch.cat([-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]], dim=-1)

    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed


# 进行kv重复以支持多头共享
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    # 提取张量的四个维度
    bs, slen, num_key_value_heads, head_dim = x.shape
    # 防呆设计
    if n_rep == 1:
        return x
    # 通过切分在num_key_value_heads维度上增加一个维度
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )


# 注意力机制实现
class Attention(nn.Module):
    def __init__(self, args: MindConfig):
        super().__init__()

        # 得出kv头的数量
        self.num_key_value_heads = (
            args.num_attention_heads
            if args.num_key_value_heads is None
            else args.num_key_value_heads
        )
        # 确保num_attention_heads可以被num_key_value_heads整除
        assert args.num_attention_heads % self.num_key_value_heads == 0

        # 导入参数
        self.n_local_heads = args.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = args.hidden_size // args.num_attention_heads

        # 对 q,k,v进行线性变换的层
        self.q_proj = nn.Linear(
            args.hidden_size, args.num_attention_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )

        # 把多头注意力的输出投影回hidden_size维度
        self.o_proj = nn.Linear(
            args.num_attention_heads * self.head_dim, args.hidden_size, bias=False
        )

        # 防止过拟合的dropout层
        self.dropout = args.dropout
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)

        # flash attention开关
        self.flash = (
            hasattr(torch.nn.functional, "scaled_dot_product_attention") and args.flash_attention
        )

    # 前向传播方法
    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        # 过去词的kv缓存
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache=False,
        attention_mask: torch.Tensor | None = None,
    ):
        # 得到输入的batch size和序列长度
        bsz, seq_len, _ = x.shape

        # 线性变换得到q,k,v
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        # 将q,k,v重塑为多头格式
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)

        # 提出cos sin表
        cos, sin = position_embeddings

        # 应用Rope位置编码,cos和sin的形状为[seq_len, head_dim]
        # apply_rotary_pos_emb的实现中，cos和sin在维度1位置被扩展以匹配q和k的形状
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

        # ------------kv cache 处理-------------------
        # 如果提供了past_key_value，则将新的k和v与缓存的k和v连接起来
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)

        # 如果需要缓存，返回拼接的k和v
        past_kv = (xk, xv) if use_cache else None

        # -----------GQA : 进行kv重复以支持多头共享----------
        # 进行矩阵旋转 torch只支持最后两个维度进行矩阵乘法，所以需要先把n_local_heads和head_dim交换位置
        xq = xq.transpose(1, 2)  # [bsz, n_local_heads, seq_len, head_dim]
        xk = repeat_kv(xk, self.n_rep).transpose(1, 2)
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)

        # ------------Attention计算-------------------
        # 优先使用flash attention，如果满足条件则调用torch的scaled_dot_product_attention，否则使用传统的点积注意力计算
        if (
            self.flash  # 条件一：初始化时启用了flash attention
            and (seq_len > 1)  # 条件二：序列长度大于1（长度为1时不需要计算注意力）
            and (past_key_value is None)  # 条件三：没有提供past_key_value（全量计算模式prefill）
            # 条件四：没有提供attention_mask，或者提供的attention_mask全为1
            and (attention_mask is None or torch.all(attention_mask == 1))
        ):
            output = F.scaled_dot_product_attention(
                xq,
                xk,
                xv,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,  # 自动开启因果掩码
            )
        else:
            # 标准实现 scores = QK^T / sqrt(d_k)
            # scores的形状为[bsz, heads, seq_len, total_len]
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)

            # ------应用注意力掩码------

            # 内部掩码（因果掩码）
            # scores[:,:,:,-seq_len]选中了scores张量中最后seq_len个位置的所有分数
            # torch.triu创建一个上三角矩阵，用于生成因果掩码
            # 右上角的元素被设置为-inf，左下角的元素被设置为0
            scores[:, :, :, -seq_len:] += torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=scores.device),
                diagonal=1,
            )

            # 外部掩码（屏蔽[PAD]或逻辑不关块）
            # attendion_mask的形状为[bsz,total_len]
            if attention_mask is not None:
                extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(
                    2
                )  # [bsz,1,1,total_len]
                # 原掩码1表示注意，0表示不注意
                extended_attention_mask = (1.0 - extended_attention_mask) * -1e9
                scores += extended_attention_mask

            # softmax归一化得到注意力权重
            # types_as(xq)确保scores的dtype与xq相同，避免数值不稳定
            # scores的形状为[bsz, heads, seq_len, total_len]
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            scores = self.attn_dropout(scores)
            # xv的形状为[bsz, n_k_v_heads, total_len, head_dim]
            output = scores @ xv  # 此时output的形状为[bsz, n_heads, seq_len, head_dim]

        # 恢复形状 + 残差dropout
        # 先reshape为[bsz, seq_len, n_heads * head_dim]找回形状，再通过线性层投影回hidden_size维度
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)  # [bsz, seq_len, hidden_size]
        output = self.resid_dropout(self.o_proj(output))

        # output输出用于后续的残差连接
        # 累积的kv缓存
        return output, past_kv


class FeedForward(nn.Module):
    def __init__(self, config: MindConfig, intermediate_size: int | None = None):
        super().__init__()

        # intermediate_size内部维度（升维）系数8/3 为了保持与原始模型参数量相似
        ff_intermediate_size = intermediate_size
        if ff_intermediate_size is None:
            ff_intermediate_size = config.intermediate_size

        if ff_intermediate_size is None:
            ff_intermediate_size = int(config.hidden_size * 8 / 3)

            # (A + B - 1 // B)的作用是实现向上取整成B的倍数，为了更好地利用GPU并行计算
            ff_intermediate_size = ((ff_intermediate_size + 64 - 1) // 64) * 64
            if intermediate_size is None:
                config.intermediate_size = ff_intermediate_size

        # 定义三层线性变换，以及选定silu作为激活函数
        self.gate_proj = nn.Linear(config.hidden_size, ff_intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, ff_intermediate_size, bias=False)
        self.down_proj = nn.Linear(ff_intermediate_size, config.hidden_size, bias=False)
        # ACT2FN是transformers里激活函数的映射表，支持'silu','gelu'等
        self.act_fn = ACT2FN[config.hidden_act]
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        # * 是逐元素乘法，gate_proj的输出经过激活函数后与up_proj的输出相乘，形成了一个门控机制
        gated = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))


# MoE模块
class MOEFeedForward(nn.Module):
    def __init__(self, config: MindConfig):
        super().__init__()
        self.config = config

        # 门控网络
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

        # 专家集合
        self.experts = nn.ModuleList(
            [
                FeedForward(config, intermediate_size=config.moe_intermediate_size)
                for _ in range(config.num_experts)
            ]
        )
        # 激活函数
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        batch_size, seq_len, hidden_size = x.shape

        # 1.【平铺数据】：把所有 Token 排成一长队，形状变为 (总Token数, hidden_size)
        x_flat = x.view(-1, hidden_size)

        # 2.【计算得分】：让 Gate 给每个 Token 分配专家的倾向性打分。
        # scores 形状 （总token数，专家评分）
        scores = F.softmax(self.gate(x_flat), dim=-1)

        # 3.【Top-K 路由】：为每个 Token 挑出得分最高的 K 个专家。
        # topk_weight: 挑出的最高分数值 ,topk_idx: 对应的专家编号
        topk_weight, topk_idx = torch.topk(
            scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False
        )

        # 4.【权重归一化】：把挑出来的 K 个权重重新按比例放大，使其和恢复到 1
        if self.config.norm_topk_prob:
            # topk_idx , topk_weight 形状为【num_tokens , k (得分高的前k专家)】
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

        # 5.存放容器：创建一个和 x_flat 形状一样的全 0 矩阵，用来装各个专家的计算结果
        y = torch.zeros_like(x_flat)

        # 6.【稀疏计算核心】：遍历每一个专家，让它们只处理分配给自己的 Token。
        for i, expert in enumerate(self.experts):
            mask = topk_idx == i
            # any()：只要有一个是 True，就是 True。
            # 该序列中有专家被使用
            if mask.any():
                # token_idx 得到的是一个一维列表，比如 [1, 5, 12]，代表第1、5、12个词归当前专家管
                # .nonzero(): 找出上面所有标记为 True 的位置索引（行号），返回的是二维格式。.flatten()变成一位数组
                token_idx = mask.any(dim=-1).nonzero().flatten()

                # pytorch的布尔索引，只取mask == true的元素
                weight = topk_weight[mask].view(-1, 1)

                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                # DDP 防呆：未命中任何 Token 的专家在 DDP 下没有梯度会报错，
                # 用 0 * 参数和把其参数挂进计算图（非原地写法，避免原地修改破坏 autograd 版本计数）
                y = y + 0 * sum(p.sum() for p in expert.parameters())

        # 7. 【负载均衡损失 (Auxiliary Loss)】
        # 注意：本块必须在专家循环之外，只计算一次
        # self.config.router_aux_loss_coef是一个调节系数
        if self.training and self.config.router_aux_loss_coef > 0:
            # 统计实际负载：one_hot 后形状为 (num_tokens, k, E)，先对 k 维求和再对 token 求平均，
            # 得到每个专家实际分到的路由次数占比（k>1 时不会被重复放大 k 倍）
            load = F.one_hot(topk_idx, self.config.num_experts).float().sum(dim=1).mean(dim=0)

            # 计算偏心罚款：Switch Transformer 标准 aux loss = E * sum(load_i * score_i)，
            # 其中 score_i 为每个 expert 的平均 routing 分数，乘积越大代表越偏心，惩罚越重。
            self.aux_loss = (
                (load * scores.mean(0)).sum()
                * self.config.num_experts
                * self.config.router_aux_loss_coef
            )
        else:
            # 推理阶段：不需要算 Loss，生成一个与 scores 物理属性完全相同、形状为标量 0 的替身
            self.aux_loss = scores.new_zeros(1).squeeze()

        return y.view(batch_size, seq_len, hidden_size)


# 拼接Transformer块，包含一个Attention层和一个FeedForward层，以及两个RmsNorm层
class TransformerBlock(nn.Module):
    def __init__(self, layer_id: int, config: MindConfig):
        super().__init__()
        self.layer_id = layer_id
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = self.hidden_size // self.num_attention_heads

        # 初始化注意力和前馈网络
        self.self_attn = Attention(config)
        # 根据 config.use_moe 选择普通 FFN 或 MoE FFN
        self.ffn = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

        # 每个子层前的RmsNorm
        self.input_layernorm = RmsNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RmsNorm(config.hidden_size, eps=config.rms_norm_eps)

    # 前向传播方法，输入参数主要对齐Attention层和FeedForward层的输入输出
    def forward(
        self,
        hidden_states,
        position_embeddings,
        past_key_value=None,
        use_cache=False,
        attention_mask=None,
    ):
        # 残差连接模式：先做LayerNorm -> Attention -> 残差相加 -> LayerNorm -> FFN -> 残差相加
        # 保存残差以供后续相加
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings,
            past_key_value,
            use_cache,
            attention_mask,
        )
        hidden_states = residual + hidden_states

        # ffn子层
        hidden_states = hidden_states + self.ffn(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value


# 按结构图拼接整个模型
class MindModel(nn.Module):
    def __init__(self, config: MindConfig):
        super().__init__()
        self.config = config

        # 词嵌入层
        self.vocab_size, self.num_hidden_layers = (
            config.vocab_size,
            config.num_hidden_layers,
        )
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # 预计算Rope位置编码表
        freqs_cos, freqs_sin = precompute_freqs(
            dim=config.hidden_size // config.num_attention_heads,
            end=config.max_position_embeddings,
            rope_base=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )
        # 将频率表注册为buffer，确保它们在模型保存和加载时被正确处理,不存在参数汇中
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

        # 堆叠Transformer块
        self.layers = nn.ModuleList(
            [TransformerBlock(i, config) for i in range(config.num_hidden_layers)]
        )

        # dropout和最后的RmsNorm层
        self.dropout = nn.Dropout(config.dropout)
        self.norm = RmsNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        **kwargs,
    ):
        # inpu_ids的形状为[bsz, seq_len]
        bsz, seq_len = input_ids.shape

        # huggingface 兼容性检查 hasattr函数检查past_key_values是否具有"layers"属性，
        # 如果有则说明它是一个包含层信息的对象，而不是预期的列表格式，因此将其设置为None。
        if hasattr(past_key_values, "layers"):
            past_key_values = None

        # A or B: 如果past_key_values为None，则创建一个长度为num_hidden_layers的列表，；否则直接使用past_key_values
        past_key_values = past_key_values or [None] * self.num_hidden_layers

        # 计算start_pos：如果存在past，则start_pos为已有past序列长度
        # past_key_values[0] 形如 (k, v)，k.shape = [bsz, past_seq_len, n_kv_heads, head_dim]
        # shape[1] 对应past_seq_len，即已经缓存的序列长度，作为当前输入序列的起始位置
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        # 从预计算的频率表中切片得到当前输入序列所需的cos和sin
        position_embeddings = (
            self.freqs_cos[start_pos : start_pos + seq_len],
            self.freqs_sin[start_pos : start_pos + seq_len],
        )

        # 词嵌入
        hidden_states = self.dropout(self.embed_tokens(input_ids))

        # 逐层前向，通过zip把layer和对应的past_key_value配对,逐层添加kv缓存
        presents = []
        # layer就是TransformerBlock对象，past_key_value是对应层的缓存
        # enumerate提供层索引layer_idx
        for layer_idx, (layer, past_key_value) in enumerate(zip(self.layers, past_key_values)):
            # 一层一层地前向传播，输入hidden_states
            hidden_states, present = layer(
                # 1. 绝对核心输入（张量）：全行业默契排在最前，直接按位置传，代码简洁
                hidden_states,
                position_embeddings,
                # 2. 控制开关与缓存（可选参数）：【必须】带上等号（关键字传参）！
                # 作用：无视底层 layer 的接收顺序。防止把 cache 当作 mask 传进去，
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask,
            )
            # transformer块的输出hidden_states作为下一层的输入，
            # present_key_value被收集到presents列表中以供返回,一共num_hidden_layers层
            presents.append(present)

        # 最后经过RmsNorm层
        hidden_states = self.norm(hidden_states)

        # 汇总所有 MoE 层的负载均衡辅助损失（非 MoE 层无 aux_loss，自动跳过）
        aux_loss = sum(
            [layer.ffn.aux_loss for layer in self.layers if isinstance(layer.ffn, MOEFeedForward)],
            hidden_states.new_zeros(1).squeeze(),
        )
        return hidden_states, presents, aux_loss


# -------------配合hugging face进行封装-----------------
# 继承 PreTrainedModel 和 GenerationMixin
# 获得了 .from_pretrained() (加载模型) 和 .generate() (生成对话)


class MindCausalLM(PreTrainedModel, GenerationMixin):
    # 告诉 HF 底层：“加载 config.json 时，请用 MindConfig
    config_class = MindConfig

    def __init__(self, config: MindConfig):
        super().__init__(config)
        self.model = MindModel(config)

        # 输出层：将 hidden_size 映射回 vocab_size 以预测下一个
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # 权重绑定：输出层权重与输入词嵌入层权重共享，减少模型参数量并提升训练稳定性
        self.model.embed_tokens.weight = self.lm_head.weight

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        # "标准答案"（训练时提供）用于计算损失，与input_ids形状相同，包含每个位置的正确下一个词ID
        labels: torch.Tensor | None = None,
        # 0表示全算(训练用)，1表示只算最后一个字(聊天用) Union是格式兼容
        logits_to_keep: int | torch.Tensor = 0,
        **args,
    ):
        # 前向传播得到 hidden_states（为后续的Linear层与计算损失熵准备）、presents 和 aux_loss
        hidden_states, presents, aux_loss = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args,
        )

        # 进行切片处理
        # 如果是聊天模式 (logits_to_keep=1)，slice_indices 就是 slice(-1, None)，代表只取最后一个词
        # 如果是训练模式 (logits_to_keep=0)，slice_indices 就是 slice(0, None)，代表全保留
        # isinstance(logits_to_keep, int) 检查 logits_to_keep 是否为整数，如果是则创建一个 slice 对象；
        # 如果不是(即为torch.Tensor)，则直接使用 logits_to_keep 作为切片索引
        slice_indices = (
            slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        )

        # 通过线性层得到最终的logits，形状为[bsz, seq_len, vocab_size]
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        # 如果提供了labels，则计算交叉熵损失
        loss = None
        if labels is not None:
            # 进行错位处理
            # 模型预测的砍掉最后一个词；标签则砍掉第一个词
            # contiguous() 确保切片后的张量在内存中是连续的(切片底层是改变了指针)
            shift_logits = logits[..., :-1, :].contiguous()

            # labels形状是[bsz , seq_len]
            shift_labels = labels[..., 1:].contiguous()

            # 开始计算，为了符合c++的交叉熵函数
            loss = F.cross_entropy(
                # 动态展平前置维度 (-1 自动推导行数) 并保留最后的 vocab_size 维度，将 3D 张量重塑为 2D 矩阵
                shift_logits.view(-1, shift_logits.size(-1)),
                # 暴力展平所有维度 (-1)，将 2D 标签矩阵重塑为 1D 向量
                shift_labels.view(-1),
                # 遇到为了对齐凑数用的 [PAD] 字符 (通常设为-100)，直接无视，不扣分
                ignore_index=-100,
            )
        # 根据hugging face 进行打包
        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=presents,
            hidden_states=hidden_states,
        )
        # 添加Moe的loss
        output.aux_loss = aux_loss

        return output
