"""
=============================================================================
模型配置文件 (Model Configuration)
=============================================================================
这个文件定义了 Transformer 模型的所有超参数（hyperparameters）。
超参数 = 在训练前由人设定的参数，不会被模型自己学习。

对于小白来说，你可以把这里理解成"模型的设置面板"——
所有可以调节的旋钮都集中在这里，方便统一管理和修改。
=============================================================================
"""


class TransformerConfig:
    """
    Transformer 模型的配置类。

    把所有参数集中在一个类里，好处是：
    1. 不用到处传 10 个参数，只传 1 个 config 对象就够了
    2. 改参数时只需改一个地方
    3. 保存/加载模型时，配置也跟着一起走
    """

    def __init__(
        self,
        # ── 词汇表相关 ──────────────────────────────────────────
        vocab_size=10000,   # 词汇表大小：模型"认识"多少个不同的词
                            # 太大的词汇表会占用更多显存，太小则很多词不认识

        # ── 模型维度相关 ────────────────────────────────────────
        d_model=512,        # 模型的"宽度"：每个词用一个 512 维的向量表示
                            # 这是 Transformer 最核心的参数，所有子层都用这个维度
                            # 典型值：小模型 256-512，大模型 768-4096+
        d_ff=2048,          # 前馈网络的隐藏层维度（通常是 d_model 的 4 倍）
                            # FFN: d_model → d_ff → d_model（先扩大再缩小）

        # ── 注意力相关 ──────────────────────────────────────────
        n_heads=8,          # 多头注意力的"头"数
                            # 每个头关注输入的不同方面，多头 = 多个角度同时看
                            # d_model 必须能被 n_heads 整除！
        n_layers=6,         # 编码器（Encoder）和解码器（Decoder）各有多少层
                            # 层数越多 → 模型越"深" → 能学到更复杂的模式
                            # 但训练也更慢、更容易过拟合

        # ── 正则化相关（防止过拟合） ─────────────────────────────
        dropout=0.1,        # Dropout 比例：训练时随机"关掉" 10% 的神经元
                            # 防止模型死记硬背训练数据（过拟合）
                            # 0.1 = 10%，常见范围 0.05 ~ 0.3

        # ── 位置编码相关 ────────────────────────────────────────
        max_len=5000,       # 模型能处理的最大序列长度
                            # 一句话最多有多少个词。超过这个长度的输入会被截断

        # ── 训练相关 ────────────────────────────────────────────
        pad_idx=0,          # 填充（padding）标记的索引
                            # 因为同一个 batch 里的句子长度不同，
                            # 短的句子后面会用 0 来补齐，0 就是 pad_idx
        label_smoothing=0.1 # 标签平滑：不要让模型对预测 100% 自信
                            # 比如正确答案是"猫"，不给 100% 概率，只给 90%
                            # 剩下的 10% 分给其他词，让模型更"谦虚"，泛化更好
    ):
        # ── 保存所有参数为实例属性 ──────────────────────────────
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.max_len = max_len
        self.pad_idx = pad_idx
        self.label_smoothing = label_smoothing

        # ── 自动计算的派生参数 ──────────────────────────────────
        # 每个注意力头的维度 = 总维度 ÷ 头数
        # 比如 d_model=512, n_heads=8 → d_k=64
        # 8 个头各看 64 维，拼接起来 = 8 × 64 = 512 = d_model ✓
        self.d_k = d_model // n_heads

        # 安全检查：d_model 必须能被 n_heads 整除
        assert d_model % n_heads == 0, (
            f"d_model ({d_model}) 必须能被 n_heads ({n_heads}) 整除！"
            f" 否则多头注意力的维度对不上。"
        )

    def __repr__(self):
        """打印配置时的友好显示"""
        return (
            f"TransformerConfig(\n"
            f"  vocab_size={self.vocab_size}, d_model={self.d_model}, d_ff={self.d_ff},\n"
            f"  n_heads={self.n_heads}, n_layers={self.n_layers}, dropout={self.dropout},\n"
            f"  max_len={self.max_len}, d_k={self.d_k}\n"
            f")"
        )


# ── 预设配置：开箱即用的几种配置方案 ─────────────────────────────

def small_config():
    """小模型配置：适合快速实验，CPU 也能跑"""
    return TransformerConfig(
        vocab_size=5000,
        d_model=256,
        d_ff=1024,
        n_heads=4,
        n_layers=3,
        dropout=0.1,
        max_len=1024,
    )


def base_config():
    """基础配置：论文《Attention Is All You Need》中的标准配置"""
    return TransformerConfig(
        vocab_size=37000,
        d_model=512,
        d_ff=2048,
        n_heads=8,
        n_layers=6,
        dropout=0.1,
        max_len=512,
    )


def tiny_config():
    """迷你配置：极致轻量，适合理解代码逻辑，秒级训练"""
    return TransformerConfig(
        vocab_size=1000,
        d_model=64,
        d_ff=256,
        n_heads=2,
        n_layers=2,
        dropout=0.1,
        max_len=128,
    )
