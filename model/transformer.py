"""
=============================================================================
完整 Transformer 模型 — 把所有模块组装起来！
=============================================================================
这是整个项目的主文件，把之前写的所有组件拼成一个完整可用的模型。

Transformer 的完整数据流：

    输入（源语言）                    目标（已生成部分）
        │                                  │
        ▼                                  ▼
  ┌──────────┐                      ┌──────────┐
  │ Embedding│                      │ Embedding│
  │(词嵌入+位置)│                    │(词嵌入+位置)│
  └──────────┘                      └──────────┘
        │                                  │
        ▼                                  ▼
  ┌──────────┐                      ┌──────────┐
  │ Encoder  │                      │ Decoder  │◄──── 编码器输出
  │ (×N层)   │─────────────────────►│ (×N层)   │     (作为 K,V)
  └──────────┘                      └──────────┘
        │                                  │
        ▼                                  ▼
  编码器输出                         ┌──────────┐
  (给解码器用)                       │  Linear  │
                                    │+ Softmax │
                                    └──────────┘
                                          │
                                          ▼
                                    词汇表概率分布
                                   （选概率最高的词）

训练时和推理时的区别：
- 训练：一次输入完整的目标句子（用 mask 防止看到未来词），
  高效并行计算所有位置的损失
- 推理：一个一个词地生成，每次把新生成的词拼到后面，再预测下一个词
  （这叫"自回归生成"）
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embedding import Embeddings
from .encoder import Encoder
from .decoder import Decoder


class Transformer(nn.Module):
    """
    Transformer 完整模型

    用法示例：
        config = TransformerConfig(vocab_size=10000, d_model=512, ...)
        model = Transformer(config)

        # 训练
        src = torch.randint(0, 10000, (32, 50))   # 32 句源语言，每句 50 词
        tgt = torch.randint(0, 10000, (32, 48))   # 32 句目标语言，每句 48 词
        logits = model(src, tgt)                    # (32, 48, 10000)
        loss = criterion(logits, tgt_labels)        # 计算损失
        loss.backward()                             # 反向传播
        optimizer.step()                            # 更新参数

        # 推理（生成）
        generated = model.generate(src, max_len=100)  # 自动生成翻译
    """

    def __init__(self, config):
        """
        参数：
            config: TransformerConfig 对象，包含所有超参数
        """
        super().__init__()
        self.config = config

        # ── 1. 源语言嵌入层（编码器用） ────────────────────────
        self.src_embed = Embeddings(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            max_len=config.max_len,
            dropout=config.dropout,
            pad_idx=config.pad_idx,
        )

        # ── 2. 目标语言嵌入层（解码器用） ──────────────────────
        # 通常源语言和目标语言使用不同的词汇表，但这里简化为共享
        self.tgt_embed = Embeddings(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            max_len=config.max_len,
            dropout=config.dropout,
            pad_idx=config.pad_idx,
        )

        # ── 3. 编码器 ────────────────────────────────────────
        self.encoder = Encoder(
            d_model=config.d_model,
            n_heads=config.n_heads,
            d_ff=config.d_ff,
            n_layers=config.n_layers,
            dropout=config.dropout,
        )

        # ── 4. 解码器 ────────────────────────────────────────
        self.decoder = Decoder(
            d_model=config.d_model,
            n_heads=config.n_heads,
            d_ff=config.d_ff,
            n_layers=config.n_layers,
            vocab_size=config.vocab_size,
            dropout=config.dropout,
        )

        # ── 5. 参数初始化 ────────────────────────────────────
        # 好的初始化能让训练更快收敛
        self._init_parameters()

    def _init_parameters(self):
        """
        Xavier/Glorot 初始化：让每层的输出方差 ≈ 输入方差，
        防止信号在前向/反向传播中爆炸或消失。
        """
        for p in self.parameters():
            if p.dim() > 1:  # 只初始化权重矩阵，偏置保持默认
                nn.init.xavier_uniform_(p)

    def _create_padding_mask(self, x):
        """
        创建填充掩码 (Padding Mask)

        作用：让注意力机制忽略 <pad>（填充）标记的位置。

        比如输入是 ["猫", "吃", "鱼", "<pad>", "<pad>"]，
        掩码让模型只关注前 3 个位置，忽略后 2 个填充。

        参数：
            x: (batch, seq_len) ← 标记索引序列
        返回：
            mask: (batch, 1, 1, seq_len) ← 值为 1/0
        """
        # x != pad_idx → True 的位置是真实词，False 是填充
        mask = (x != self.config.pad_idx).unsqueeze(1).unsqueeze(2)
        # shape: (batch, 1, 1, seq_len)
        return mask

    def _create_causal_mask(self, seq_len, device):
        """
        创建因果掩码 (Causal Mask / Look-ahead Mask)

        作用：防止解码器在预测第 i 个词时"偷看"第 i+1 个及之后的词。

        原理：创建一个上三角全为 0 的矩阵
        比如 seq_len=4 时：
            [[1, 0, 0, 0],    ← 位置 0 只能看到位置 0
             [1, 1, 0, 0],    ← 位置 1 只能看到位置 0,1
             [1, 1, 1, 0],    ← 位置 2 只能看到位置 0,1,2
             [1, 1, 1, 1]]    ← 位置 3 可以看到所有位置

        这保证了模型在生成时不"作弊"——不能提前知道答案。
        """
        # torch.tril: 保留下三角（含对角线），上三角置 0
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool))
        # tril = "triangle lower"（下三角），刚好是我们需要的
        mask = mask.unsqueeze(0).unsqueeze(0)
        # shape: (1, 1, seq_len, seq_len)
        return mask

    def forward(self, src, tgt):
        """
        训练时的前向传播

        参数：
            src: (batch, src_seq_len) ← 源语言句子（词的索引）
            tgt: (batch, tgt_seq_len) ← 目标语言句子（词的索引）

        返回：
            logits: (batch, tgt_seq_len, vocab_size) ← 每个位置的预测分数

        注意：
            训练时不需要 softmax，因为 nn.CrossEntropyLoss 内部会自动做。
            只需要返回 logits（未归一化的分数）即可。
        """
        # ── 创建掩码 ─────────────────────────────────────────
        # 编码器掩码：忽略源语言中的 <pad>
        src_mask = self._create_padding_mask(src)

        # 解码器掩码 = 填充掩码 + 因果掩码
        tgt_pad_mask = self._create_padding_mask(
            tgt[:, :-1]  # 输入去掉最后一个词（shift right）
        )
        tgt_causal_mask = self._create_causal_mask(
            tgt.size(1) - 1, tgt.device
        )
        # 合并：两者都满足时才允许注意
        tgt_mask = tgt_pad_mask & tgt_causal_mask

        # ── 编码器：理解源语言 ────────────────────────────────
        src_embedded = self.src_embed(src)           # 嵌⼊ + 位置编码
        encoder_output = self.encoder(src_embedded, src_mask)

        # ── 解码器：生成目标语言 ──────────────────────────────
        # 目标输入右移一位（shift right）：
        # 是要预测的下一个词
        # 比如目标 = [BOS, 我, 爱, 你, EOS]
        # 输入 =   [BOS, 我, 爱, 你]       (去掉最后一个)
        # 标签 =   [我,  爱, 你, EOS]       (去掉第一个)
        tgt_input = tgt[:, :-1]                     # 去掉最后一个词
        tgt_embedded = self.tgt_embed(tgt_input)     # 嵌入 + 位置编码
        logits = self.decoder(tgt_embedded, encoder_output, src_mask, tgt_mask)

        return logits

    @torch.no_grad()
    def generate(self, src, max_len=100, bos_token=1, eos_token=2):
        """
        推理时生成目标序列（贪心解码 / Greedy Decoding）

        参数：
            src:        (1, src_seq_len) ← 一个源语言句子
            max_len:    最大生成长度
            bos_token:  句子开始标记 (Beginning of Sentence)
            eos_token:  句子结束标记 (End of Sentence)

        返回：
            generated: list[int] ← 生成的目标序列（词的索引）

        生成过程：
        1. 编码器读入源语言 → encoder_output
        2. 从 [BOS] 开始，每次预测下一个词
        3. 把预测的词拼到序列后面
        4. 重复直到遇到 [EOS] 或达到最大长度
        """
        self.eval()  # 切换到评估模式（关闭 Dropout）

        device = src.device

        # ── 编码器：只运行一次 ─────────────────────────────────
        src_mask = self._create_padding_mask(src)
        src_embedded = self.src_embed(src)
        encoder_output = self.encoder(src_embedded, src_mask)

        # ── 解码器：逐词生成 ──────────────────────────────────
        # 从 BOS 标记开始
        generated = [bos_token]

        for _ in range(max_len - 1):
            # 把当前已生成的序列变成 tensor
            tgt = torch.tensor([generated], device=device)  # (1, cur_len)

            # 创建因果掩码（只需要因果掩码，因为已生成序列没有 pad）
            tgt_mask = self._create_causal_mask(tgt.size(1), device)

            # 解码
            tgt_embedded = self.tgt_embed(tgt)
            logits = self.decoder(tgt_embedded, encoder_output, src_mask, tgt_mask)

            # 取最后一个位置的 logits（只有最后一个位置的输出对应"下一个词"的预测）
            next_token_logits = logits[0, -1, :]  # (vocab_size,)

            # 贪心选择：直接取概率最高的词
            next_token = next_token_logits.argmax().item()

            # 添加到生成序列
            generated.append(next_token)

            # 遇到 EOS 就停止
            if next_token == eos_token:
                break

        return generated

    def count_parameters(self):
        """统计模型参数数量（帮助了解模型大小）"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"总参数量: {total:,}")
        print(f"可训练参数: {trainable:,}")
        return total
