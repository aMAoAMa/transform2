"""
=============================================================================
嵌入层 (Embedding Layer) — 把"词"变成"向量"
=============================================================================
在 NLP（自然语言处理）中，计算机不认识文字，只认识数字。
所以第一步就是把每个词转换成一个数字向量，这个过程叫"嵌入"（Embedding）。

本模块包含两个关键组件：
1. TokenEmbedding: 词嵌入 — 把"猫"变成 [0.1, -0.3, 0.7, ...]
2. PositionalEncoding: 位置编码 — 告诉模型"这个词在句子中的第几个位置"

为什么需要位置编码？
  因为 Transformer 是并行处理所有词的（不像 RNN 一个一个读），
  所以它天然不知道词的先后顺序。位置编码就是给每个位置打上"序号标签"。
=============================================================================
"""

import math
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    词嵌入层 (Token Embedding)

    功能：把词汇表中的每个词映射到一个固定长度的向量。

    打个比方：
    - 词汇表是一本字典，每个词有一个编号（索引）
    - 词嵌入就是给每个词赋予一个"特征向量"
    - 含义相近的词，向量也相近（比如"猫"和"狗"的向量距离很近）

    实现上，PyTorch 的 nn.Embedding 就是一个可训练的查找表：
    输入：[2, 5, 8]  （词的索引）
    输出：[[v2], [v5], [v8]]  （每个词对应的向量）
    """

    def __init__(self, vocab_size, d_model, pad_idx=0):
        """
        参数：
            vocab_size (int): 词汇表大小（有多少个不同的词）
            d_model (int):    每个词的向量维度（模型的"宽度"）
            pad_idx (int):    填充标记的索引，这个位置的向量永远不更新
        """
        super().__init__()

        # nn.Embedding 就是一个形状为 (vocab_size, d_model) 的大矩阵
        # 每一行 = 一个词的向量
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,  # 一共有多少个词
            embedding_dim=d_model,       # 每个词用多少维向量表示
            padding_idx=pad_idx          # 填充位置的向量始终为 0
        )

        # 对每个词的向量做缩放：乘以 sqrt(d_model)
        # 为什么要缩放？
        # 因为后面会把词嵌入和位置编码相加，两者的数值范围需要匹配
        # 不缩放的话，位置编码可能会被词嵌入"淹没"
        self.scale = math.sqrt(d_model)

    def forward(self, x):
        """
        前向传播：把词索引变成向量，并缩放。

        输入 x: (batch_size, seq_len)
            比如 [[2, 5, 8, 0, 0]] → 2 句话，每句 5 个词（0 是填充）

        输出: (batch_size, seq_len, d_model)
            d_model 维的向量序列
        """
        # Step 1: 查表获取嵌入向量
        embedded = self.embedding(x)  # (batch, seq_len, d_model)

        # Step 2: 乘以缩放因子
        return embedded * self.scale


class PositionalEncoding(nn.Module):
    """
    位置编码 (Positional Encoding)

    功能：给每个位置生成一个独特的"位置签名"，加到词向量上。

    原理（来自论文《Attention Is All You Need》）：
    使用正弦和余弦函数的组合来编码位置信息。

    对于位置 pos 和维度 i：
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))   ← 偶数维用 sin
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))   ← 奇数维用 cos

    为什么用 sin/cos？
    1. 值域在 [-1, 1] 之间，和词嵌入的量级匹配
    2. 不同位置产生的编码是不同的（可以区分位置）
    3. 模型可以通过学习来关注"相对位置"（pos+k 的编码可由 pos 的编码线性表示）
    4. 不需要训练，是固定的数学公式
    """

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        """
        参数：
            d_model (int):  每个位置的编码维度（要和词嵌入的维度一致）
            max_len (int):  最大序列长度（预先算好这么多位置的编码）
            dropout (float): Dropout 比例
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # ── 预先计算所有位置的编码 ──────────────────────────────
        # 创建一个形状为 (max_len, d_model) 的矩阵来存储编码

        # Step 1: 创建位置索引 [0, 1, 2, ..., max_len-1]
        position = torch.arange(max_len).unsqueeze(1)  # (max_len, 1)
        # unsqueeze(1) 就是把形状从 (max_len,) 变成 (max_len, 1)
        # 为什么要这样？因为后面要做广播乘法

        # Step 2: 创建维度索引，计算频率分母
        # div_term = 10000^(2i/d_model)，i 走遍每个维度
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        # 这里用了一个数学技巧：
        # 10000^(2i/d_model) = exp(2i/d_model * ln(10000))
        #                     = exp(i * (2*ln(10000)/d_model))
        # 取负数 = exp(i * (-2*ln(10000)/d_model))
        # 实际代码中用的是 -log(10000)/d_model 再乘 2i
        # 等价于上面的公式

        # Step 3: 计算位置编码矩阵
        pe = torch.zeros(max_len, d_model)  # 初始化全零矩阵

        # 偶数维度（0, 2, 4, ...）: 用 sin
        pe[:, 0::2] = torch.sin(position * div_term)
        # position: (max_len, 1), div_term: (d_model/2,)
        # 广播后: (max_len, d_model/2) → 填入偶数列

        # 奇数维度（1, 3, 5, ...）: 用 cos
        pe[:, 1::2] = torch.cos(position * div_term)
        # 同理填入奇数列

        # Step 4: 在最前面加一个维度，变成 (1, max_len, d_model)
        # 这样方便后面和 batch 数据相加（自动广播）
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        # Step 5: 注册为 buffer
        # buffer = 不需要梯度更新的张量，但会随着模型一起保存/加载
        # 位置编码是固定的，不需要训练
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        前向传播：把位置编码加到输入上。

        输入 x: (batch_size, seq_len, d_model)
        输出:   (batch_size, seq_len, d_model)  ← 加了位置信息

        实际做的事：x = x + pe[:, :seq_len, :]
        """
        # 取出对应长度的位置编码，加到输入上
        # self.pe[:, :x.size(1), :] 截取前 seq_len 个位置
        x = x + self.pe[:, :x.size(1), :]

        # 加上 dropout 做正则化
        return self.dropout(x)


class Embeddings(nn.Module):
    """
    嵌入层组合 (Embeddings Stack)

    把「词嵌入」和「位置编码」串联起来：
    原始句子 → TokenEmbedding → +PositionalEncoding → Dropout → 输出向量序列

    这是 Transformer 的输入层，编码器和解码器都会用到。
    """

    def __init__(self, vocab_size, d_model, max_len=5000, dropout=0.1, pad_idx=0):
        """
        参数：
            vocab_size: 词汇表大小
            d_model:    嵌入维度
            max_len:    最大序列长度
            dropout:    Dropout 比例
            pad_idx:    填充标记索引
        """
        super().__init__()

        # 词嵌入：把词的索引变成向量
        self.token_embed = TokenEmbedding(vocab_size, d_model, pad_idx)

        # 位置编码：给向量加上位置信息
        self.position_encode = PositionalEncoding(d_model, max_len, dropout)

    def forward(self, x):
        """
        输入 x: (batch_size, seq_len)                    ← 词的索引
        输出:   (batch_size, seq_len, d_model)           ← 带位置信息的词向量
        """
        # Step 1: 词嵌入
        x = self.token_embed(x)

        # Step 2: 加位置编码
        x = self.position_encode(x)

        return x
