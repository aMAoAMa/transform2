"""
=============================================================================
前馈网络 (Feed-Forward Network, FFN) — 注意力之后的"思考"层
=============================================================================
注意力机制负责"交流"——让每个词看到其他所有词，融合上下文信息。
前馈网络负责"思考"——对每个词独立地做深层变换，提取更高级的特征。

可以这样理解：
- 注意力层 = 开会讨论，每个人（词）和其他人交流，获取全局信息
- 前馈网络 = 每个人回到自己的工位，独自消化刚刚讨论的内容

公式：
    FFN(x) = ReLU(x × W_1 + b_1) × W_2 + b_2

也就是：
    输入(d_model) → 扩大(d_ff) → ReLU激活 → 缩小(d_model) → 输出

为什么要先扩大再缩小？
  - 扩大 4 倍 → 给模型更大的"表达空间"来组合特征
  - ReLU 激活 → 引入非线性（没有非线性的话，多层也等于一层）
  - 缩回原大小 → 保持维度一致，方便堆叠
=============================================================================
"""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """
    位置级前馈网络 (Position-wise Feed-Forward Network)

    "Position-wise"（位置级别）的意思是：
    对序列中的每个位置，用相同的参数做相同的变换。
    不同位置之间不交互（交互是注意力层的事）。

    结构：
        Linear(d_model → d_ff) → ReLU → Dropout → Linear(d_ff → d_model) → Dropout
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        参数：
            d_model: 输入/输出维度（模型的宽度）
            d_ff:    隐藏层维度（通常是 d_model × 4）
            dropout: Dropout 比例
        """
        super().__init__()

        # 第一层线性变换：把维度从 d_model 扩到 d_ff
        # 比如从 512 → 2048，给模型更大的"思考空间"
        self.linear1 = nn.Linear(d_model, d_ff)

        # 第二层线性变换：把维度从 d_ff 缩回 d_model
        # 比如从 2048 → 512，恢复到原来的维度
        self.linear2 = nn.Linear(d_ff, d_model)

        # Dropout：随机丢弃一些激活值，防止过拟合
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        """
        输入 x: (batch_size, seq_len, d_model)
        输出:   (batch_size, seq_len, d_model)  ← 维度不变

        注意：对每个位置（每个词）独立操作，但所有位置共享同一组参数。
        这就是 "Position-wise" 的含义。
        """
        # Step 1: 线性变换 + ReLU 激活
        # ReLU(x) = max(0, x)，把所有负数变成 0
        # 这是深度学习中最常用的激活函数之一
        x = self.linear1(x)          # (batch, seq_len, d_ff)
        x = torch.relu(x)            # 非线性激活（关键！去掉非线性等于白做）
        x = self.dropout(x)          # 正则化

        # Step 2: 线性变换回原维度
        x = self.linear2(x)          # (batch, seq_len, d_model)
        x = self.dropout(x)          # 再次正则化

        return x


class GELUFeedForward(nn.Module):
    """
    使用 GELU 激活的前馈网络（现代 Transformer 的改进版）

    GELU (Gaussian Error Linear Unit)：
    - 比 ReLU 更平滑，在 0 附近不会突然截断
    - BERT、GPT 等现代模型都使用 GELU
    - 简单理解：GELU ≈ ReLU 的"平滑版本"

    公式近似：GELU(x) ≈ 0.5 × x × (1 + tanh(√(2/π) × (x + 0.044715 × x³)))
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # GELU 激活（PyTorch 内置，比手写近似更精确）
        x = self.linear1(x)
        x = F.gelu(x)               # ← 唯一的区别：ReLU → GELU
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x


# 导入 F（用于 GELU）
import torch.nn.functional as F
