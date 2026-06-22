"""
=============================================================================
演示脚本 (Demo Script) — 交互式理解 Transformer 的各个组件
=============================================================================
本脚本展示了：
1. 模型的创建和参数统计
2. 各组件的数据流动（输入 → 输出形状）
3. 注意力权重的可视化（热力图）
4. 一个完整的"前向传播"示例

运行方式：
    python demo.py

这是纯演示脚本，帮助小白理解每个模块的输入输出。
运行不需要 GPU，CPU 即可。
=============================================================================
"""

import torch
import numpy as np

# 导入模型的所有组件
from model.config import tiny_config
from model.embedding import Embeddings, TokenEmbedding, PositionalEncoding
from model.attention import ScaledDotProductAttention, MultiHeadAttention
from model.feed_forward import FeedForward
from model.encoder import EncoderLayer, Encoder
from model.decoder import DecoderLayer, Decoder
from model.transformer import Transformer


def print_separator(title):
    """打印带标题的分隔线"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def demo_embedding():
    """
    演示 1: 嵌入层
    理解：文字 → 数字向量 的过程
    """
    print_separator("演示 1: 嵌入层 (Embedding)")

    vocab_size = 1000
    d_model = 64
    seq_len = 10
    batch_size = 2

    # 模拟输入：2 句话，每句 10 个词（词的索引）
    input_ids = torch.randint(3, 100, (batch_size, seq_len))
    print(f"输入形状: {input_ids.shape} ← (batch={batch_size}, seq_len={seq_len})")
    print(f"输入内容（前5个词）: {input_ids[0, :5].tolist()}")

    # ── 词嵌入 ──────────────────────────────────────────────
    token_embed = TokenEmbedding(vocab_size, d_model)
    embedded = token_embed(input_ids)
    print(f"\n词嵌入后形状: {embedded.shape} ← (batch, seq_len, d_model={d_model})")

    # ── 位置编码 ────────────────────────────────────────────
    pos_encoder = PositionalEncoding(d_model, max_len=100)
    with_pos = pos_encoder(embedded)
    print(f"加位置编码后形状: {with_pos.shape} ← 维度不变，但值变了")

    # ── 完整嵌入层 ──────────────────────────────────────────
    embed = Embeddings(vocab_size, d_model, max_len=100)
    output = embed(input_ids)
    print(f"完整嵌入层输出: {output.shape}")

    print("\n💡 要点：嵌入层把每个词的索引变成一个 d_model 维的向量，")
    print("   并加上位置信息，让模型知道每个词在句子中的位置。")


def demo_attention():
    """
    演示 2: 注意力机制
    理解：Q、K、V 如何交互，注意力权重长什么样
    """
    print_separator("演示 2: 注意力机制 (Attention)")

    d_model = 64
    n_heads = 4
    d_k = d_model // n_heads
    seq_len = 8
    batch_size = 1

    # 模拟输入
    x = torch.randn(batch_size, seq_len, d_model)

    # ── 缩放点积注意力 ──────────────────────────────────────
    print("--- 缩放点积注意力 ---")

    # 假设已经拆分成了多头
    Q = torch.randn(batch_size, n_heads, seq_len, d_k)
    K = torch.randn(batch_size, n_heads, seq_len, d_k)
    V = torch.randn(batch_size, n_heads, seq_len, d_k)

    attn = ScaledDotProductAttention(dropout=0.0)
    output, attn_weights = attn(Q, K, V)

    print(f"Q/K/V 形状: ({batch_size}, {n_heads}, {seq_len}, {d_k})")
    print(f"注意力输出形状: {output.shape}")
    print(f"注意力权重形状: {attn_weights.shape} ← (batch, heads, seq, seq)")

    # 显示注意力热力图（纯文本版）
    print(f"\n注意力权重矩阵（第 0 个头）:")
    print("（每一行 = 该位置对所有位置的注意力分布）")
    attn_display = attn_weights[0, 0].detach().numpy()
    for i, row in enumerate(attn_display):
        bar = "".join("█" if v > 0.2 else "░" if v > 0.1 else " " for v in row)
        print(f"  位置{i}: [{bar}]")

    # ── 多头注意力 ──────────────────────────────────────────
    print("\n--- 多头注意力 ---")
    mha = MultiHeadAttention(d_model, n_heads, dropout=0.0)
    output, attn_weights = mha(x, x, x)

    print(f"输入形状: {x.shape}")
    print(f"多头注意力输出形状: {output.shape} ← 维度不变")

    print("\n💡 要点：注意力机制让每个词都能'看到'所有其他词，")
    print("   并给相关的词分配更高的权重。")


def demo_encoder():
    """
    演示 3: 编码器
    理解：如何逐层编码输入序列
    """
    print_separator("演示 3: 编码器 (Encoder)")

    d_model = 64
    n_heads = 4
    d_ff = 256
    seq_len = 10
    batch_size = 2

    x = torch.randn(batch_size, seq_len, d_model)

    # ── 单层编码器 ──────────────────────────────────────────
    enc_layer = EncoderLayer(d_model, n_heads, d_ff, dropout=0.0)
    output = enc_layer(x)
    print(f"EncoderLayer 输入: {x.shape}")
    print(f"EncoderLayer 输出: {output.shape} ← 维度不变")

    # ── 完整编码器 ──────────────────────────────────────────
    encoder = Encoder(d_model, n_heads, d_ff, n_layers=2, dropout=0.0)
    output = encoder(x)
    print(f"\nEncoder (2层) 输入: {x.shape}")
    print(f"Encoder (2层) 输出: {output.shape}")

    print("\n💡 要点：编码器逐层提取特征，每层包含自注意力+前馈网络，")
    print("   输出的是包含上下文信息的向量序列。")


def demo_decoder():
    """
    演示 4: 解码器
    理解：解码器如何结合编码器输出进行生成
    """
    print_separator("演示 4: 解码器 (Decoder)")

    d_model = 64
    n_heads = 4
    d_ff = 256
    vocab_size = 1000
    src_len = 10    # 源语言长度
    tgt_len = 8     # 目标语言长度
    batch_size = 2

    # 模拟编码器输出（通常由 Encoder 产生）
    encoder_output = torch.randn(batch_size, src_len, d_model)

    # 模拟解码器输入（目标语言的嵌入向量）
    tgt_input = torch.randn(batch_size, tgt_len, d_model)

    # ── 单层解码器 ──────────────────────────────────────────
    dec_layer = DecoderLayer(d_model, n_heads, d_ff, dropout=0.0)
    output = dec_layer(tgt_input, encoder_output)
    print(f"DecoderLayer 输入: {tgt_input.shape}")
    print(f"Encoder 输出（作为 K,V）: {encoder_output.shape}")
    print(f"DecoderLayer 输出: {output.shape}")

    # ── 完整解码器 ──────────────────────────────────────────
    decoder = Decoder(d_model, n_heads, d_ff, n_layers=2, vocab_size=vocab_size, dropout=0.0)
    logits = decoder(tgt_input, encoder_output)
    print(f"\nDecoder (2层) 输出 logits: {logits.shape}")
    print(f"  ↑ (batch={batch_size}, tgt_len={tgt_len}, vocab_size={vocab_size})")
    print(f"  每个位置输出一个大小为 {vocab_size} 的向量，表示每个词的概率分数")

    print("\n💡 要点：解码器有三层——自注意力（看已生成的词）、")
    print("   交叉注意力（参考编码器输出）、前馈网络。")


def demo_full_model():
    """
    演示 5: 完整模型
    理解：端到端的 Transformer 如何使用
    """
    print_separator("演示 5: 完整 Transformer 模型")

    config = tiny_config()
    print(f"模型配置:\n{config}")

    model = Transformer(config)
    model.count_parameters()

    # ── 模拟训练 ────────────────────────────────────────────
    print("\n--- 模拟一次训练步骤 ---")
    src = torch.randint(3, config.vocab_size, (4, 8))   # 4 句源语言，每句 8 词
    tgt = torch.randint(3, config.vocab_size, (4, 7))   # 4 句目标语言，每句 6 词+EOS

    print(f"源语言输入: {src.shape} ← (batch=4, src_len=8)")
    print(f"目标语言输入: {tgt.shape} ← (batch=4, tgt_len=7)")

    logits = model(src, tgt)
    print(f"模型输出 logits: {logits.shape}")
    print(f"  ↑ (batch=4, tgt_len-1=6, vocab_size={config.vocab_size})")

    # ── 模拟推理（生成） ────────────────────────────────────
    print("\n--- 模拟推理（生成） ---")
    single_src = torch.randint(3, config.vocab_size, (1, 8))

    generated = model.generate(single_src, max_len=20)
    print(f"源语言输入: {single_src[0].tolist()}")
    print(f"生成的目标序列: {generated}")
    print(f"生成序列长度: {len(generated)}")

    print("\n💡 要点：训练时一次输入完整句子（高效），推理时逐词生成。")
    print("   BOS=1 表示句子开始，EOS=2 表示句子结束。")


def demo_data_flow_summary():
    """
    演示 6: 数据流总结
    展示每一层的输入输出形状变化
    """
    print_separator("演示 6: 数据流总结")

    print("""
    Transformer 数据的形状变化之旅：

    原始文本
      │  分词 (Tokenization)
      ▼
    (batch, seq_len)              ← 词的索引序列
      │  Embedding
      ▼
    (batch, seq_len, d_model)     ← 每个词变成 d_model 维向量
      │  Encoder (×N 层)
      ▼
    (batch, src_len, d_model)     ← 编码后的上下文表示
      │
      │  ┌─────────────────────────┐
      │  │ 作为 K, V 传给 Decoder   │
      │  └─────────────────────────┘
      │  Decoder (×N 层)
      ▼
    (batch, tgt_len, vocab_size)  ← 每个位置对每个词的预测分数
      │  Softmax
      ▼
    (batch, tgt_len, vocab_size)  ← 概率分布（每行加起来=1）
      │  argmax
      ▼
    (batch, tgt_len)              ← 选概率最高的词 = 生成结果

    关键参数说明：
    - batch: 一次处理多少句子
    - seq_len/src_len/tgt_len: 句子有多少个词
    - d_model: 每个词用多少维向量表示（模型的"宽度"）
    - vocab_size: 词汇表有多少个词

    训练 vs 推理：
    - 训练：并行输入整个目标句子，用 mask 防止偷看
    - 推理：逐词生成，每次预测下一个词
    """)


def main():
    print("=" * 70)
    print("  🧠 Transformer 架构演示程序")
    print("  一步一步理解每个组件的工作原理")
    print("=" * 70)

    # 按顺序演示每个组件
    demo_embedding()
    demo_attention()
    demo_encoder()
    demo_decoder()
    demo_full_model()
    demo_data_flow_summary()

    print("\n" + "=" * 70)
    print("  演示完成！建议结合源码注释深入学习。")
    print("  下一步可以尝试：")
    print("    1. 修改 model/config.py 中的参数，观察参数量的变化")
    print("    2. 运行 python train.py 体验训练流程")
    print("    3. 在 demo_attention() 中打印完整的注意力热力图")
    print("=" * 70)


if __name__ == '__main__':
    main()
