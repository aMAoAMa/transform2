"""
=============================================================================
训练脚本 (Training Script) — 一个完整的训练示例
=============================================================================
本脚本演示了如何训练一个 Transformer 模型，包括：
1. 准备数据（这里用随机数据模拟，实际使用中需要替换为真实数据）
2. 训练循环（逐个 epoch 迭代，更新参数）
3. 损失计算（交叉熵损失 + 标签平滑）
4. 学习率调度（Warmup + Decay，训练初期逐步增大学习率）

运行方式：
    python train.py

本脚本使用随机生成的假数据，目的是展示训练流程。
如果要真正使用，需要替换 DataLoader 部分，加载你的真实数据。
=============================================================================
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
import math

# 导入我们的模型
from model.config import TransformerConfig, small_config
from model.transformer import Transformer


# ============================================================================
# 1. 数据集定义
# ============================================================================

class DummyTranslationDataset(Dataset):
    """
    虚拟翻译数据集（演示用）

    在真实场景中，你需要：
    1. 读取真实的双语平行语料（比如中英文对照的句子）
    2. 用分词器（Tokenizer）把句子转成词的索引
    3. 构造成 Dataset

    这里用随机整数模拟，让代码可以运行起来。
    """

    def __init__(self, num_samples=1000, src_max_len=30, tgt_max_len=30, vocab_size=10000):
        """
        参数：
            num_samples: 样本数量
            src_max_len: 源语言句子最大长度
            tgt_max_len: 目标语言句子最大长度
            vocab_size:  词汇表大小
        """
        self.num_samples = num_samples
        self.src_max_len = src_max_len
        self.tgt_max_len = tgt_max_len
        self.vocab_size = vocab_size

    def __len__(self):
        """返回数据集大小"""
        return self.num_samples

    def __getitem__(self, idx):
        """
        返回一条数据：(源语言句子, 目标语言句子)

        注意：真实场景下，这里的句子应该是有意义的词索引序列。
        这里用随机数演示。
        """
        # 随机生成长度（在 max_len 的 50% ~ 100% 之间）
        src_len = torch.randint(self.src_max_len // 2, self.src_max_len, (1,)).item()
        tgt_len = torch.randint(self.tgt_max_len // 2, self.tgt_max_len, (1,)).item()

        # 随机生成词的索引（跳过 0，0 是 padding）
        src = torch.randint(3, self.vocab_size, (src_len,))
        tgt = torch.randint(3, self.vocab_size, (tgt_len,))

        # 在目标句子开头加 BOS（1），结尾加 EOS（2）
        tgt = torch.cat([
            torch.tensor([1]),    # BOS (Beginning of Sentence)
            tgt,
            torch.tensor([2]),    # EOS (End of Sentence)
        ])

        return src, tgt


def collate_fn(batch):
    """
    批处理函数 (Collate Function)

    因为同一 batch 中的句子长度不同，需要填充到相同长度。
    短句子后面补 0（pad_idx），方便组成 batch 矩阵。

    参数：
        batch: [(src1, tgt1), (src2, tgt2), ...]

    返回：
        src_padded: (batch, max_src_len) ← 填充后的源语言
        tgt_padded: (batch, max_tgt_len) ← 填充后的目标语言
    """
    src_list, tgt_list = zip(*batch)

    # 找到这个 batch 里最长的句子长度
    max_src_len = max(len(s) for s in src_list)
    max_tgt_len = max(len(t) for t in tgt_list)

    # 填充：每个句子后面补 0 到统一长度
    src_padded = torch.stack([
        torch.cat([s, torch.zeros(max_src_len - len(s), dtype=torch.long)])
        for s in src_list
    ])
    tgt_padded = torch.stack([
        torch.cat([t, torch.zeros(max_tgt_len - len(t), dtype=torch.long)])
        for t in tgt_list
    ])

    return src_padded, tgt_padded


# ============================================================================
# 2. 学习率调度器
# ============================================================================

class WarmupScheduler:
    """
    Warmup 学习率调度器

    论文《Attention Is All You Need》中提出的调度策略：

        lr = d_model^(-0.5) × min(step^(-0.5), step × warmup^(-1.5))

    分成两个阶段：
    1. Warmup（预热）阶段：学习率从 0 线性增长到峰值
       （训练刚开始时，模型参数是随机的，太大的学习率会"炸"）
    2. Decay（衰减）阶段：学习率随步数逐渐下降
       （训练后期需要更小的步长来精细调整）

    画出来就像一个"先升后降"的曲线。
    """

    def __init__(self, optimizer, d_model, warmup_steps=4000):
        """
        参数：
            optimizer:     PyTorch 优化器
            d_model:       模型维度
            warmup_steps:  预热步数（何时达到峰值学习率）
        """
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.current_step = 0

        # 初始学习率为 0
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = 0.0

    def step(self):
        """更新学习率（每个训练步调用一次）"""
        self.current_step += 1

        # 计算当前的学习率
        lr = self._get_lr()

        # 更新优化器中的学习率
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def _get_lr(self):
        """根据公式计算当前学习率"""
        step = self.current_step
        warmup = self.warmup_steps

        # 论文中的公式
        lr = (self.d_model ** -0.5) * min(
            step ** -0.5,                    # Decay 部分
            step * (warmup ** -1.5)          # Warmup 部分
        )
        return lr

    def get_current_lr(self):
        """返回当前学习率"""
        return self.optimizer.param_groups[0]['lr']


# ============================================================================
# 3. 标签平滑损失
# ============================================================================

class LabelSmoothingLoss(nn.Module):
    """
    标签平滑交叉熵损失 (Label Smoothing Cross Entropy Loss)

    普通的交叉熵：正确答案给 100% 概率，错误答案给 0%
    标签平滑：    正确答案给 90% 概率，剩下的 10% 分给所有错误答案

    好处：
    - 防止模型过于"自信"（overconfident）
    - 提高泛化能力（在没见过的数据上表现更好）
    - 让 softmax 输出的分布在训练时更平滑

    公式：
        loss = (1 - epsilon) × CE(y, pred) + epsilon × CE(uniform, pred)
        其中 CE = 交叉熵，epsilon = 平滑系数
    """

    def __init__(self, num_classes, smoothing=0.1, pad_idx=0):
        """
        参数：
            num_classes: 词汇表大小（分类数）
            smoothing:   平滑系数（0.1 = 10% 分给错误答案）
            pad_idx:     填充索引（不计算填充位置的损失）
        """
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.pad_idx = pad_idx
        self.confidence = 1.0 - smoothing  # 正确答案的概率（如 0.9）

    def forward(self, pred, target):
        """
        参数：
            pred:   (batch, seq_len, vocab_size) ← 模型预测的 logits
            target: (batch, seq_len)              ← 真实的标签索引

        返回：
            loss: 标量损失值
        """
        # Step 1: 对 logits 做 log_softmax
        log_probs = torch.log_softmax(pred, dim=-1)

        # Step 2: 创建"平滑后的标签"
        # 原本的 one-hot 是 [0, 0, 1, 0, ...]
        # 平滑后变成 [eps/N, eps/N, 1-eps, eps/N, ...]
        # 其中 eps = smoothing, N = vocab_size
        smooth_labels = torch.full_like(
            log_probs,                                          # 同样形状
            self.smoothing / (self.num_classes - 1)            # 均匀分配 eps
        )
        smooth_labels.scatter_(
            -1, target.unsqueeze(-1), self.confidence          # 正确位置放 1-eps
        )

        # Step 3: 计算损失
        # loss = - sum(smooth_labels * log_probs)
        loss = -(smooth_labels * log_probs).sum(dim=-1)

        # Step 4: 忽略 padding 位置的损失
        mask = (target != self.pad_idx).float()
        loss = (loss * mask).sum() / mask.sum()  # 除以有效词数取平均

        return loss


# ============================================================================
# 4. 训练主循环
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, scheduler, device):
    """
    训练一个 epoch

    参数：
        model:       Transformer 模型
        dataloader:  数据加载器
        criterion:   损失函数
        optimizer:   优化器
        scheduler:   学习率调度器
        device:      设备（CPU 或 GPU）

    返回：
        avg_loss: 本 epoch 的平均损失
    """
    model.train()  # 切换到训练模式（启用 Dropout 等）
    total_loss = 0.0
    total_tokens = 0

    for batch_idx, (src, tgt) in enumerate(dataloader):
        # 把数据移到目标设备
        src = src.to(device)
        tgt = tgt.to(device)

        # ── 前向传播 ────────────────────────────────────────
        # 模型输入：src（源语言），tgt（目标语言）
        # 模型输出：logits（预测分数）
        logits = model(src, tgt)  # (batch, tgt_len, vocab_size)

        # ── 计算损失 ────────────────────────────────────────
        # tgt[:, 1:] 去掉开头的 BOS，对应"要预测的词"
        # tgt[:, :-1] 是输入，已经在前向传播中去掉了结尾的 EOS
        # 详见 transformer.py 中的 forward 方法
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),  # (batch*tgt_len, vocab_size)
            tgt[:, 1:].reshape(-1)                 # (batch*tgt_len,)
        )

        # ── 反向传播 ────────────────────────────────────────
        optimizer.zero_grad()  # 清零梯度
        loss.backward()        # 反向传播（计算梯度）

        # 梯度裁剪：防止梯度爆炸
        # 如果梯度的模长超过 1.0，就把它缩放到 1.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()       # 更新参数
        scheduler.step()       # 更新学习率

        # ── 统计损失 ────────────────────────────────────────
        total_loss += loss.item()
        total_tokens += 1

        # 每 50 个 batch 打印一次进度
        if batch_idx % 50 == 0:
            print(
                f"  Batch {batch_idx:4d}/{len(dataloader)} | "
                f"Loss: {loss.item():.4f} | "
                f"LR: {scheduler.get_current_lr():.2e}"
            )

    avg_loss = total_loss / total_tokens
    return avg_loss


def train():
    """
    完整训练流程
    """
    # ── 超参数设置 ──────────────────────────────────────────
    BATCH_SIZE = 32        # 每批样本数
    NUM_EPOCHS = 10        # 训练轮数
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {DEVICE}")

    # ── 创建模型配置（使用小模型，方便快速实验） ──────────────
    config = small_config()
    print(config)

    # ── 创建模型 ────────────────────────────────────────────
    model = Transformer(config).to(DEVICE)
    model.count_parameters()
    print(f"模型已创建，共 {sum(p.numel() for p in model.parameters()):,} 个参数")

    # ── 创建数据集和数据加载器 ──────────────────────────────
    print("\n创建数据集...")
    train_dataset = DummyTranslationDataset(
        num_samples=1000,
        src_max_len=30,
        tgt_max_len=30,
        vocab_size=config.vocab_size,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,         # 打乱数据顺序
        collate_fn=collate_fn,  # 自定义批处理（填充）
        num_workers=0,          # 数据加载的进程数（0 表示主进程加载）
    )
    print(f"训练样本数: {len(train_dataset)}")
    print(f"每个 epoch 的 batch 数: {len(train_loader)}")

    # ── 创建损失函数 ────────────────────────────────────────
    criterion = LabelSmoothingLoss(
        num_classes=config.vocab_size,
        smoothing=config.label_smoothing,
        pad_idx=config.pad_idx,
    )

    # ── 创建优化器 ─────────────────────────────────────────
    # Adam: 目前最常用的优化器，结合了动量和自适应学习率
    # betas=(0.9, 0.98)：论文推荐的对 Transformer 更友好的参数
    optimizer = Adam(
        model.parameters(),
        lr=0.0,                # 初始学习率设为 0，由 scheduler 控制
        betas=(0.9, 0.98),     # 动量参数
        eps=1e-9,              # 防止除零
    )

    # ── 创建学习率调度器 ───────────────────────────────────
    scheduler = WarmupScheduler(optimizer, d_model=config.d_model, warmup_steps=4000)

    # ── 训练循环 ───────────────────────────────────────────
    print("\n开始训练！")
    print("=" * 60)

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")

        # 训练一个 epoch
        avg_loss = train_epoch(model, train_loader, criterion, optimizer, scheduler, DEVICE)

        print(f"Epoch {epoch} 完成 | 平均 Loss: {avg_loss:.4f}")
        print("-" * 60)

        # 每 5 个 epoch 保存一次模型
        if epoch % 5 == 0:
            save_path = f"transformer_epoch_{epoch}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'config': config,
            }, save_path)
            print(f"模型已保存到: {save_path}")

    print("\n训练完成！🎉")


if __name__ == '__main__':
    train()
