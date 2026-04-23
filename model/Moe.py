class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        
        # 【门控网络/路由器】：负责给每个 Token 打分，决定它分配给哪个专家。
        # 输入维度是 hidden_size (Token特征)，输出维度是 num_experts (专家数量/坑位)。
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        
        # 【专家集合】：实例化多个标准的 FeedForward (前馈网络)，放在一个列表中。
        # 这里的 `_` 是占位符，表示单纯将实例化动作重复 num_experts 次。
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        
        # 【激活函数】：从全局字典 ACT2FN 中，根据配置文件动态查找到对应的激活函数（如 nn.SiLU()）。
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        # 获取当前批次数据的形状：batch_size (批次数), seq_len (序列长度), hidden_size (特征维度)
        batch_size, seq_len, hidden_size  = x.shape
        
        # 1. 【平铺数据】：把所有 Token 排成一长队，形状变为 (总Token数, hidden_size)，方便批量处理。
        x_flat = x.view(-1, hidden_size)
        
        # 2. 【计算得分】：让 Gate 给每个 Token 分配专家的倾向性打分。
        # dim=-1 保证每个 Token 针对所有专家的打分(概率)加起来等于 1。
        # scores 形状 （总token数，专家评分）
        scores = F.softmax(self.gate(x_flat), dim=-1)
        
        # 3. 【Top-K 路由】：为每个 Token 挑出得分最高的 K 个专家。
        # topk_weight: 挑出的最高分数值 (比如 [0.6, 0.1])
        # topk_idx: 对应的专家编号 (比如 [2号, 0号])
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        
        # 4. 【权重归一化】：把挑出来的 K 个权重重新按比例放大，使其和恢复到 1，防止信号/能量衰减。
        # + 1e-20 极小数是为了防止遇到全零时触发除以 0 报错。
        if self.config.norm_topk_prob: 
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            
        # 5. 【准备输出容器】：创建一个和 x_flat 形状一样的全 0 矩阵，用来装各个专家的计算结果。
        y = torch.zeros_like(x_flat)
        
        # 6. 【专家派单计算 (稀疏计算核心)】：遍历每一个专家，让它们只处理分配给自己的 Token。
        for i, expert in enumerate(self.experts):
            # 生成掩码 (Mask)：找出当前第 i 号专家需要处理哪些 Token (举手示意)
            mask = (topk_idx == i)
            # any()：只要有一个是 True，就是 True。
            # 如果有 Token 选中了当前专家 (当前专家有活儿干)
            if mask.any():
                # 提取出这些 Token 的具体行号/编号
                # token_idx 最终得到的是一个一维列表，比如 [1, 5, 12]，代表第1、5、12个词归当前专家管。
                # 拆解来看：
                # 1. mask.any(dim=-1) : 因为每个词选了 K 个专家，只要这 K 个志愿里包含了当前专家，这个词就被标记为 True。
                # 2. .nonzero()       : 找出上面所有标记为 True 的位置索引（行号），返回的是二维格式如 [[1], [5], [12]]。
                # 3. .flatten()       : 把多余的括号拍平，变成最简单的一维数组 [1, 5, 12]，方便后面直接去原矩阵里“抓人”。
                token_idx = mask.any(dim=-1).nonzero().flatten()
                
                # 提取出这些 Token 对应的路由权重，并立成列向量，方便后续矩阵相乘
                # -1 是“自动推断”，1 是“固定为 1 列”
                weight = topk_weight[mask].view(-1, 1)
                
                # 执行计算与合并：
                # expert(x_flat[token_idx]): 只把选中的 Token 送进专家网络计算。
                # * weight: 专家算完的结果乘以对应的权重比例。
                # .to(y.dtype): 统一数据类型，防止混合精度训练时类型不匹配报错。
                # y.index_add_: 把最终结果按行号 (token_idx) 累加回总容器 y 中。
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
                
            # -------------------------------------------------------------------------
            # 【DDP 分布式训练防崩死补丁】
            # 背景：在多显卡并行训练(DDP)时，如果某个专家这轮没分到任何 Token，它的参数就不会参与计算。
            #       DDP 收集不到它的梯度，就会认为死机了，导致整个训练卡死。
            # 作用：假装让这个专家的参数参与了计算，给 DDP 交个差。
            # 
            # 拆解来看：
            # 1. p.sum() for p in expert.parameters() : 把该专家所有参数矩阵各自内部求和。
            # 2. sum(...)                             : 把所有矩阵的和再加起来，变成一个终极标量数字。
            # 3. * 0                                  : 核心魔法！把这个终极数字乘以 0，变成绝对的 0。
            # 4. y[0, 0] +=                           : 把这个 0，随便找个最安全的位置（第0行第0列的元素）加进去。
            #
            # 结果：y 的实际数值毫无变化(+0)。但在 PyTorch 的计算图里，y 确实“用到了”该专家的参数。
            #       反向传播时，系统会给该专家所有参数下发一个 0.0 的梯度，DDP 顺利打卡下班！
            # -------------------------------------------------------------------------
            elif self.training:
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
                
        # 7. 【负载均衡损失 (Auxiliary Loss)】：防止 Gate 偏心，导致某些专家撑死、某些专家饿死。
            #self.config.router_aux_loss_coef 就是一个调节开关，用来控制模型在训练时有多么卖力地去实现“专家负载均衡”。
        if self.training and self.config.router_aux_loss_coef > 0:
            # 统计实际负载：用 one_hot 把编号转成表格，再纵向求平均，算出每个专家实际分到了百分之几的 Token。
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            
            # 计算偏心罚款：实际负载(load) * 预期负载(scores.mean) 求和，乘积越大代表越偏心，惩罚越重。
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            # 推理测试阶段不需要算 Loss，生成一个与 scores 物理属性完全相同、形状为标量 0 的替身，防止外层代码报错。
            self.aux_loss = scores.new_zeros(1).squeeze()
            
        # 8. 【恢复形状】：把排成一长队的计算结果 y，重新变回原始的 3D 形状 (batch_size, seq_len, hidden_dim) 并输出。
        return y.view(batch_size, seq_len, hidden_size)