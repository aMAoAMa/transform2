"""
=============================================================================
解码器 (Decoder) — Transformer 的"写作"模块
=============================================================================
解码器负责"生成"输出序列。它读入编码器的结果和已经生成的部分输出，
预测下一个词是什么。

结构（每一层）：
    ┌──────────────────────────────────────────┐
    │  输入向量（已生成的部分）                    │
    │    ↓                                      │
    │  ┌─────────────────────────────────┐      │
    │  │ 1. 掩码多头自注意力               │      │
    │  │    (Masked Self-Attention)       │      │
    │  │    只能看到当前位置之前的词         │      │
    │  │    （不能"偷看"未来的答案！）       │      │
    │  ├─────────────────────────────────┤      │
    │  │ + 残差连接 + LayerNorm           │      │
    │  └─────────────────────────────────┘      │
    │    ↓                                      │
    │  ┌─────────────────────────────────┐      │
    │  │ 2. 交叉注意力                     │      │
    │  │    (Cross-Attention)             │      │
    │  │    Q 来自解码器，K/V 来自编码器    │      │
    │  │    解码器"参考"编码器的理解         │      │
    │  ├─────────────────────────────────┤      │
    │  │ + 残差连接 + LayerNorm           │      │
    │  └─────────────────────────────────┘      │
    │    ↓                                      │
    │  ┌─────────────────────────────────┐      │
    │  │ 3. 前馈网络                       │      │
    │  ├─────────────────────────────────┤      │
    │  │ + 残差连接 + LayerNorm           │      │
    │  └─────────────────────────────────┘      │
    │    ↓                                      │
    │  输出向量                                  │
    └──────────────────────────────────────────┘

解码器和编码器的区别：
1. 多了一个"交叉注意力"层（Cross-Attention），连接编码器和解码器
2. 自注意力层使用了"掩码"（Mask），防止看到未来的词
=============================================================================
"""

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .feed_forward import FeedForward


class DecoderLayer(nn.Module):
    """
    解码器的一层 (Decoder Layer)

    包含三个子层：
    1. 掩码自注意力（只看过去，不看未来）
    2. 交叉注意力（参考编码器的输出）
    3. 前馈网络（独立变换）
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        """
        参数：
            d_model: 模型维度
            n_heads: 注意力头数
            d_ff:    前馈网络隐藏层维度
            dropout: Dropout 比例
        """
        super().__init__()

        # ── 子层 1: 掩码多头自注意力 ───────────────────────────
        # 和编码器的自注意力一样，但会加上"未来不可见"的掩码
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)

        # ── 子层 2: 交叉注意力 ────────────────────────────────
        # Q 来自解码器的上一子层输出（"我想知道什么"）
        # K、V 来自编码器的最终输出（"源语言说了什么"）
        # 这是编码器和解码器之间唯一的连接
        self.cross_attention = MultiHeadAttention(d_model, n_heads, dropout)

        # ── 子层 3: 前馈网络 ──────────────────────────────────
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        # ── 三个 LayerNorm（每个子层一个） ─────────────────────
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        参数：
            x:              (batch, tgt_seq_len, d_model) ← 解码器输入
            encoder_output: (batch, src_seq_len, d_model) ← 编码器输出
            src_mask:        源语言的填充掩码
            tgt_mask:        目标语言的"未来不可见"掩码

        返回：
            x: (batch, tgt_seq_len, d_model) ← 解码后的表示
        """
        # ── 子层 1: 掩码自注意力 ＋ 残差 ＋ LayerNorm ──────────
        residual = x
        x = self.norm1(x)
        # Q=K=V=x，使用 tgt_mask 防止"偷看"未来的词
        attn_output, _ = self.self_attention(x, x, x, tgt_mask)
        x = residual + self.dropout(attn_output)

        # ── 子层 2: 交叉注意力 ＋ 残差 ＋ LayerNorm ────────────
        # Q 来自解码器（x），K 和 V 来自编码器（encoder_output）
        # 解码器通过这个层"参考"源语言的信息
        residual = x
        x = self.norm2(x)
        cross_output, _ = self.cross_attention(x, encoder_output, encoder_output, src_mask)
        x = residual + self.dropout(cross_output)

        # ── 子层 3: 前馈网络 ＋ 残差 ＋ LayerNorm ─────────────
        residual = x
        x = self.norm3(x)
        ff_output = self.feed_forward(x)
        x = residual + self.dropout(ff_output)

        return x


class Decoder(nn.Module):
    """
    完整的解码器 (Decoder Stack)

    把 N 个 DecoderLayer 堆叠在一起。
    最后通过一个线性层 + Softmax 输出对下一个词的预测概率。
    """

    def __init__(self, d_model, n_heads, d_ff, n_layers, vocab_size, dropout=0.1):
        """
        参数：
            d_model:   模型维度
            n_heads:   注意力头数
            d_ff:      前馈网络隐藏层维度
            n_layers:  解码器层数
            vocab_size: 目标语言词汇表大小
            dropout:   Dropout 比例
        """
        super().__init__()

        # ── 堆叠 N 层解码器 ───────────────────────────────────
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # ── 最终 LayerNorm ───────────────────────────────────
        self.norm = nn.LayerNorm(d_model)

        # ── 输出投影层：把 d_model 维向量映射到词汇表大小 ─────
        # 输出每个词的"logits"（未归一化的概率）
        self.output_projection = nn.Linear(d_model, vocab_size)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        参数：
            x:              (batch, tgt_seq_len, d_model) ← 目标语言嵌入
            encoder_output: (batch, src_seq_len, d_model)  ← 编码器输出
            src_mask:        源语言填充掩码
            tgt_mask:        目标语言因果掩码

        返回：
            logits: (batch, tgt_seq_len, vocab_size) ← 每个位置对每个词的预测分数
        """
        # 逐层传递
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)

        # 最终归一化
        x = self.norm(x)

        # 映射到词汇表大小（为每个位置输出一个概率分布）
        logits = self.output_projection(x)

        return logits
