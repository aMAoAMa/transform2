"""
=============================================================================
编码器 (Encoder) — Transformer 的"阅读理解"模块
=============================================================================
编码器负责"理解"输入序列。它读入一句话，输出一串包含上下文信息的向量。

结构（每一层）：
    ┌──────────────────────────────────────┐
    │  输入向量                              │
    │    ↓                                  │
    │  ┌─────────────────────────────┐      │
    │  │ 1. 多头自注意力              │      │
    │  │    (Self-Attention)         │      │
    │  │    每个词可以关注所有其他词    │      │
    │  ├─────────────────────────────┤      │
    │  │ + 残差连接 (Residual)       │      │
    │  │ + 层归一化 (LayerNorm)      │      │
    │  └─────────────────────────────┘      │
    │    ↓                                  │
    │  ┌─────────────────────────────┐      │
    │  │ 2. 前馈网络 (Feed-Forward)   │      │
    │  │    每个词独立地做非线性变换    │      │
    │  ├─────────────────────────────┤      │
    │  │ + 残差连接 (Residual)       │      │
    │  │ + 层归一化 (LayerNorm)      │      │
    │  └─────────────────────────────┘      │
    │    ↓                                  │
    │  输出向量                              │
    └──────────────────────────────────────┘

残差连接 (Residual Connection) 是什么？
  简单说就是：输出 = 输入 + 子层的输出
  好比考试时，你可以在原有知识基础上"修正"答案，
  而不是完全忘掉原来的知识重新作答。这样梯度能更好地传播。

层归一化 (Layer Normalization) 是什么？
  把每个样本的每一层输出标准化为均值 0、方差 1。
  让训练更稳定、收敛更快。好比把所有学生的成绩拉平到同一尺度。
=============================================================================
"""

import torch
import torch.nn as nn

# 导入本项目自己写的模块
from .attention import MultiHeadAttention
from .feed_forward import FeedForward


class EncoderLayer(nn.Module):
    """
    编码器的一层 (Encoder Layer)

    Transformer 由多个相同的层堆叠而成，
    每一层包含：
    1. 多头自注意力 + 残差 + LayerNorm
    2. 前馈网络 + 残差 + LayerNorm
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

        # ── 子层 1: 多头自注意力 ───────────────────────────────
        # Q=K=V=输入本身，所以叫"自"注意力
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)

        # ── 子层 2: 前馈网络 ──────────────────────────────────
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        # ── 两个子层各有一个 LayerNorm ─────────────────────────
        # LayerNorm 对最后一维（d_model）做归一化
        self.norm1 = nn.LayerNorm(d_model)  # 注意力后的归一化
        self.norm2 = nn.LayerNorm(d_model)  # 前馈网络后的归一化

        # ── Dropout ──────────────────────────────────────────
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, mask=None):
        """
        参数：
            x:    (batch, seq_len, d_model) ← 输入序列
            mask: 注意力掩码，用于屏蔽填充位置

        返回：
            x: (batch, seq_len, d_model) ← 编码后的序列
        """
        # ── 子层 1: 自注意力 + 残差连接 + LayerNorm ───────────
        # 残差连接：把输入加到子层的输出上
        # 为什么要先 norm？这是 "Pre-LN" 方案（在子层之前归一化），
        # 比原论文的 "Post-LN"（在子层之后归一化）训练更稳定
        residual = x                           # 保存原始输入（用于残差连接）
        x = self.norm1(x)                      # 先 LayerNorm
        attn_output, _ = self.self_attention(x, x, x, mask)  # Q=K=V=x（自注意力）
        x = residual + self.dropout(attn_output)  # 残差连接 + Dropout

        # ── 子层 2: 前馈网络 + 残差连接 + LayerNorm ───────────
        residual = x                           # 再次保存（用于第二个残差）
        x = self.norm2(x)                      # 先 LayerNorm
        ff_output = self.feed_forward(x)       # 前馈网络
        x = residual + self.dropout(ff_output) # 残差连接 + Dropout

        return x


class Encoder(nn.Module):
    """
    完整的编码器 (Encoder Stack)

    把 N 个 EncoderLayer 堆叠在一起。
    第一层接收嵌入后的输入，最后一层输出编码结果。

    Encoder 的输出会传给 Decoder 的交叉注意力层，
    作为 Key 和 Value（提供源语言的信息）。
    """

    def __init__(self, d_model, n_heads, d_ff, n_layers, dropout=0.1):
        """
        参数：
            d_model:  模型维度
            n_heads:  注意力头数
            d_ff:     前馈网络隐藏层维度
            n_layers: 编码器层数
            dropout:  Dropout 比例
        """
        super().__init__()

        # ── 堆叠 N 层编码器 ───────────────────────────────────
        # nn.ModuleList 是 PyTorch 中存放子模块的列表，
        # 和普通 Python list 的区别：ModuleList 里的模块会被正确追踪和训练
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # ── 最后一层 LayerNorm ───────────────────────────────
        # 在所有编码层之后再做一次归一化，让输出更稳定
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        """
        参数：
            x:    (batch, src_seq_len, d_model) ← 源语言的嵌入向量
            mask: 源语言的填充掩码

        返回：
            x: (batch, src_seq_len, d_model) ← 编码后的上下文表示
        """
        # 逐层传递：每一层的输出作为下一层的输入
        for layer in self.layers:
            x = layer(x, mask)

        # 最终归一化
        x = self.norm(x)

        return x
