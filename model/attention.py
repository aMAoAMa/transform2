"""
=============================================================================
注意力机制 (Attention Mechanism) — Transformer 的灵魂
=============================================================================
这是 Transformer 最核心的模块。论文的名字就叫《Attention Is All You Need》
（注意力就是你需要的全部），可见注意力机制有多重要。

通俗理解注意力：
  读一句话 "猫喜欢吃鱼，狗喜欢吃骨头"。
  当你问"猫喜欢吃什么？"时，你会把注意力集中在"猫"附近的词上，
  而不是平均地看每个词。这就是注意力机制的思想 ——
  不是所有词都同等重要，要根据"查询"来给不同的词分配不同的权重。

本模块实现了两种注意力：
1. ScaledDotProductAttention — 缩放点积注意力（最底层的计算单元）
2. MultiHeadAttention       — 多头注意力（把多个注意力拼在一起）
=============================================================================
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """
    缩放点积注意力 (Scaled Dot-Product Attention)

    这是注意力机制最基础的数学运算，公式如下：

        Attention(Q, K, V) = softmax(Q × K^T / √d_k) × V

    让我们逐个理解这三个矩阵：
    ┌───────┬──────────────────────────────────────────────────┐
    │ 符号  │  含义（用"查字典"来类比）                         │
    ├───────┼──────────────────────────────────────────────────┤
    │  Q    │  Query（查询）：你想查什么？"猫"这个词想问"谁和我有关？" │
    │  K    │  Key（键）：每个词是什么？"我是主语""我是宾语"等标签     │
    │  V    │  Value（值）：每个词实际包含什么信息？真正的词义        │
    │  d_k  │  Key 的维度，用于缩放，防止点积结果太大                │
    └───────┴──────────────────────────────────────────────────┘

    计算步骤：
    1. 计算 Q 和 K 的点积 → 得到"相关性分数"矩阵
       （Q 的每一行和 K 的每一行做点积，分数越高 = 越相关）
    2. 除以 √d_k → 缩放（防止分数太大导致 softmax 梯度消失）
    3. 经过 softmax → 变成概率分布（所有分数加起来 = 1）
    4. 用概率加权 V → 得到最终输出
       （相关性高的词获得更大的权重，它的信息被更多地保留）
    """

    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        """
        参数：
            query: (batch, n_heads, seq_len, d_k)  ← 查询
            key:   (batch, n_heads, seq_len, d_k)  ← 键
            value: (batch, n_heads, seq_len, d_k)  ← 值
            mask:  (batch, 1, seq_len, seq_len) or None ← 掩码，用于屏蔽某些位置

        返回：
            output:        (batch, n_heads, seq_len, d_k) ← 注意力输出
            attention_map: (batch, n_heads, seq_len, seq_len) ← 注意力权重（用于可视化）
        """
        d_k = query.size(-1)

        # ── Step 1: 计算注意力分数 ─────────────────────────────
        # Q @ K^T: (..., seq_len, d_k) × (..., d_k, seq_len) = (..., seq_len, seq_len)
        # 结果矩阵的第 i 行第 j 列 = 第 i 个 query 和第 j 个 key 的相关性
        scores = torch.matmul(query, key.transpose(-2, -1))

        # ── Step 2: 缩放 ──────────────────────────────────────
        # 除以 √d_k。为什么？
        # 假设 Q 和 K 的每个元素都是均值为 0、方差为 1 的随机数，
        # 那么点积结果的方差 = d_k，除以 √d_k 后方差回到 1。
        # 如果方差太大 → softmax 输出会非常"极端"（接近 0 或 1）
        # → 梯度接近 0 → 模型学不动
        scores = scores / math.sqrt(d_k)

        # ── Step 3: 应用掩码（可选） ──────────────────────────
        # 掩码的作用：把某些位置的分数设为 -∞，这样 softmax 之后概率 = 0
        # 两种常见的掩码场景：
        #   a) Padding Mask: 忽略填充的 <pad> 标记
        #   b) Look-ahead Mask: 解码时不能"偷看"未来的词
        if mask is not None:
            # masked_fill: 把 mask==0 的位置填成 -1e9（≈ -∞）
            scores = scores.masked_fill(mask == 0, -1e9)

        # ── Step 4: Softmax → 概率分布 ────────────────────────
        # dim=-1 表示沿着最后一维（每一行）做 softmax
        # 结果：每一行的所有分数加起来 = 1
        attention_weights = F.softmax(scores, dim=-1)

        # Dropout 正则化：随机丢掉一些注意力连接
        attention_weights = self.dropout(attention_weights)

        # ── Step 5: 加权求和 ──────────────────────────────────
        # 用注意力权重去加权 V
        # (..., seq_len, seq_len) × (..., seq_len, d_k) = (..., seq_len, d_k)
        # 含义：对于每个 query 位置，把 value 里的所有词按权重加起来
        output = torch.matmul(attention_weights, value)

        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    多头注意力 (Multi-Head Attention)

    为什么需要"多头"？
    单个注意力只能学到一种"关系模式"（比如"主语-谓语"关系）。
    多头注意力 = 把 Q、K、V 分别拆成 n_heads 份，
    每个头独立做注意力计算，最后把结果拼在一起。

    类比：
    一个头可能学会关注"语法关系"（主谓宾），
    另一个头可能学会关注"语义关系"（同义词），
    又一个头可能学会关注"位置关系"（相邻的词）。

    多个头 = 多个角度同时看问题 = 更丰富的理解

    公式：
        MultiHead(Q, K, V) = Concat(head_1, ..., head_h) × W_O
        其中 head_i = Attention(Q × W_Qi, K × W_Ki, V × W_Vi)
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        """
        参数：
            d_model: 模型的维度（= 所有头拼接后的总维度）
            n_heads: 注意力头的数量
            dropout: Dropout 比例
        """
        super().__init__()

        # 安全检查
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除！"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # 每个头的维度

        # ── 线性变换层：把输入映射到 Q、K、V 空间 ──────────────
        # 输入维度: d_model，输出维度: d_model（等于 n_heads × d_k）
        self.W_Q = nn.Linear(d_model, d_model)  # Query 变换
        self.W_K = nn.Linear(d_model, d_model)  # Key 变换
        self.W_V = nn.Linear(d_model, d_model)  # Value 变换

        # ── 输出变换：把多头的结果拼起来后再做一次线性变换 ──────
        self.W_O = nn.Linear(d_model, d_model)

        # ── 缩放点积注意力（底层的计算） ───────────────────────
        self.attention = ScaledDotProductAttention(dropout)

        self.dropout = nn.Dropout(p=dropout)

    def _split_heads(self, x):
        """
        把张量拆成多个头。

        输入: (batch, seq_len, d_model)
        输出: (batch, n_heads, seq_len, d_k)

        过程：
        1. 把最后一维从 d_model 变成 (n_heads, d_k)
        2. 交换维度，让 n_heads 放到 batch 后面
        """
        batch_size, seq_len, _ = x.size()

        # reshape: (batch, seq_len, n_heads, d_k)
        x = x.view(batch_size, seq_len, self.n_heads, self.d_k)

        # transpose: (batch, n_heads, seq_len, d_k)
        # 为什么要转置？因为注意力计算需要在 seq_len 和 d_k 这两个维度上做矩阵乘法
        return x.transpose(1, 2)

    def _merge_heads(self, x):
        """
        把多个头拼回一个张量（_split_heads 的逆操作）。

        输入: (batch, n_heads, seq_len, d_k)
        输出: (batch, seq_len, d_model)
        """
        batch_size, _, seq_len, _ = x.size()

        # transpose: (batch, seq_len, n_heads, d_k)
        x = x.transpose(1, 2)

        # reshape: (batch, seq_len, n_heads * d_k) = (batch, seq_len, d_model)
        return x.reshape(batch_size, seq_len, self.d_model)

    def forward(self, query, key, value, mask=None):
        """
        参数：
            query: (batch, seq_len, d_model)  ← 查询
            key:   (batch, seq_len, d_model)  ← 键
            value: (batch, seq_len, d_model)  ← 值
            mask:  (batch, seq_len, seq_len) or None

        注意：在"自注意力"（Self-Attention）中，Q = K = V = 同一个输入。
             在"交叉注意力"（Cross-Attention）中，Q 来自解码器，K/V 来自编码器。

        返回：
            output:        (batch, seq_len, d_model)
            attention_map: (batch, n_heads, seq_len, seq_len) ← 可视化用
        """
        # ── Step 1: 线性变换 ──────────────────────────────────
        # 把输入分别映射到 Q、K、V 空间
        Q = self.W_Q(query)  # (batch, seq_len, d_model)
        K = self.W_K(key)
        V = self.W_V(value)

        # ── Step 2: 拆分成多头 ────────────────────────────────
        Q = self._split_heads(Q)  # (batch, n_heads, seq_len, d_k)
        K = self._split_heads(K)
        V = self._split_heads(V)

        # ── Step 3: 缩放点积注意力（每个头独立计算） ──────────
        # mask 已经是 (batch, 1, seq_q, seq_k) 或 (batch, 1, 1, seq_k)，
        # 可以直接广播到 (batch, n_heads, seq_q, seq_k)，不需要额外 unsqueeze

        attn_output, attention_map = self.attention(Q, K, V, mask)
        # attn_output: (batch, n_heads, seq_len, d_k)
        # attention_map: (batch, n_heads, seq_len, seq_len)

        # ── Step 4: 合并多头 ──────────────────────────────────
        output = self._merge_heads(attn_output)  # (batch, seq_len, d_model)

        # ── Step 5: 最终线性变换 ──────────────────────────────
        output = self.W_O(output)

        return output, attention_map
