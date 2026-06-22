<<<<<<< HEAD
# 🧠 Transform — Transformer 架构学习项目

一个**面向小白的 Transformer 模型实现**，包含逐行中文注释，帮助你从零理解 Transformer 的每一个组件。

## 📁 项目结构

```
Transform/
├── README.md                      ← 你正在读的文件
├── model/                         ← 模型代码（核心）
│   ├── __init__.py                ← 包声明
│   ├── config.py                  ← 模型配置（超参数集中管理）
│   ├── embedding.py               ← 词嵌入 + 位置编码
│   ├── attention.py               ← 缩放点积注意力 + 多头注意力
│   ├── feed_forward.py            ← 前馈网络（FFN）
│   ├── encoder.py                 ← 编码器（Encoder）
│   ├── decoder.py                 ← 解码器（Decoder）
│   └── transformer.py             ← 完整 Transformer 模型
├── train.py                       ← 训练脚本（含完整训练循环）
└── demo.py                        ← 演示脚本（交互式理解每个组件）
```

## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch 2.0+

### 安装依赖

```bash
pip install torch numpy
```

### 运行演示

```bash
# 先运行演示，直观理解每个组件
python demo.py
```

演示程序会一步步展示：
1. **嵌入层** — 如何把文字变成向量
2. **注意力机制** — Q、K、V 如何计算
3. **编码器** — 如何理解输入序列
4. **解码器** — 如何生成输出序列
5. **完整模型** — 端到端的前向传播

### 运行训练

```bash
# 用随机数据体验训练流程
python train.py
```

## 📖 学习路线

建议按以下顺序阅读源码（从底层到顶层）：

| 顺序 | 文件 | 学什么 |
|------|------|--------|
| 1 | `model/config.py` | 理解模型的"设置面板"—超参数 |
| 2 | `model/embedding.py` | 词嵌入 + 位置编码（正弦/余弦） |
| 3 | `model/attention.py` | **核心！** Q/K/V、缩放点积、多头注意力 |
| 4 | `model/feed_forward.py` | 两层线性变换 + ReLU |
| 5 | `model/encoder.py` | 残差连接 + LayerNorm + 编码器堆叠 |
| 6 | `model/decoder.py` | 掩码自注意力 + 交叉注意力 |
| 7 | `model/transformer.py` | 组装所有组件、训练/推理流程 |
| 8 | `train.py` | 完整训练循环、学习率调度 |
| 9 | `demo.py` | 动手运行，观察数据形状变化 |

## 🎯 核心概念速览

### Transformer = Encoder + Decoder

```
输入 "猫坐在垫子上"
  │
  ▼
┌──────────┐     ┌──────────┐
│ Encoder  │ ──► │ Decoder  │ ──► 输出 "The cat sat on the mat"
│ (理解输入) │     │ (生成输出) │
└──────────┘     └──────────┘
```

### 注意力机制（最核心的概念）

```
Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V

- Q (Query):  "我想找什么？"
- K (Key):    "我是什么？"
- V (Value):  "我包含什么信息？"
```

### 残差连接

```
输出 = 输入 + 子层(输入)
```

就像考试时在原有知识基础上修正答案，而不是完全重写。

### 位置编码

因为 Transformer 是并行处理所有词的，所以需要额外的"位置信号"来告诉模型词的顺序。

## 📊 模型参数规模对比

| 配置 | d_model | n_layers | n_heads | 参数量（估算） |
|------|---------|----------|---------|---------------|
| tiny | 64 | 2 | 2 | ~50万 |
| small | 256 | 3 | 4 | ~500万 |
| base | 512 | 6 | 8 | ~6500万 |

## 🔧 可调参数说明

在 `model/config.py` 中修改以下参数来实验：

- `d_model` — 模型宽度（越大越强，但更慢）
- `n_layers` — 层数（越深越强）
- `n_heads` — 注意力头数
- `dropout` — 防过拟合
- `d_ff` — 前馈网络隐藏层大小

## 📚 参考资源

- 原论文：[Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- 图解 Transformer：[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- PyTorch 官方教程：[Transformer Tutorial](https://pytorch.org/tutorials/beginner/transformer_tutorial.html)

## 📄 License

本项目仅供学习使用。
=======
# transform
transform leaning
>>>>>>> e933497fc9b91c775695800fb28f698f140b9012
