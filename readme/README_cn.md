# Attention Is All You Need

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
[![arXiv](https://img.shields.io/badge/arXiv-1706.03762-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/1706.03762)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](../LICENSE)

[English](../README.md) | [Tiếng Việt](README_vi.md) | **中文**

本项目提供了经典论文 **["Attention Is All You Need"](../paper/article.pdf)**（Vaswani et al., NeurIPS 2017）中 **Transformer** 架构的清晰、模块化 PyTorch 从零实现（适合初学至进阶水平），并配套 **10 节循序渐进的 Jupyter Notebook 交互式教程**，帮助你透彻理解每一个组件的数学原理与内部机制。

---

## 目录

- [论文简介](#论文简介)
- [架构总览](#架构总览)
- [项目结构](#项目结构)
- [10 节课程学习路径](#10-节课程学习路径)
- [源码模块说明（`src/`）](#源码模块说明src)
- [安装与运行](#安装与运行)
- [快速使用示例](#快速使用示例)
- [引用与许可证](#引用与许可证)

---

## 论文简介

论文 **"Attention Is All You Need"**（Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin — *NIPS 2017*）提出了 **Transformer** —— 首个**完全基于注意力机制（Attention）**的序列转换模型，彻底摒弃了循环神经网络（RNN/LSTM）和卷积神经网络（CNN）。

### Transformer 的核心优势
- **高度并行化：** 与需要按时间步顺序计算 $O(n)$ 次的 RNN 不同，Self-Attention 仅需 $O(1)$ 次顺序操作即可关联序列中的所有位置。
- **极短的长距离依赖路径：** 序列中任意两个位置之间的最大路径长度为 $`O(1)`$，比 RNN ($`O(n)`$) 和 CNN ($`O(\log_k n)`$) 更容易学习长距离依赖关系。
- **卓越的实验表现：** 在 WMT 2014 英译德任务上取得 **28.4 BLEU**，在 WMT 2014 英译法任务上取得 **41.8 BLEU**，而训练成本仅为此前的 *state-of-the-art* 模型的一小部分。

论文原版 PDF 位于 [`paper/article.pdf`](../paper/article.pdf)，裁剪提取的原版插图位于 [`paper/figures/`](../paper/figures/)。

---

## 架构总览

<p align="center">
  <img src="../paper/figures/figure_1_transformer_architecture.png" alt="Transformer 模型架构" width="380" />
</p>
<p align="center"><em>Figure 1: Transformer 编码器-解码器（Encoder–Decoder）整体架构（Vaswani et al., 2017）。</em></p>

<p align="center">
  <img src="../paper/figures/figure_2_attention.png" alt="Scaled Dot-Product Attention 与 Multi-Head Attention" width="540" />
</p>
<p align="center"><em>Figure 2:（左）缩放点积注意力（Scaled Dot-Product Attention）。（右）多头注意力（Multi-Head Attention）。</em></p>

### 核心公式实现

1. **缩放点积注意力（Scaled Dot-Product Attention，第 3.2.1 节）：**
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

2. **多头注意力（Multi-Head Attention，第 3.2.2 节）：**
   $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O, \quad \text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

3. **逐位置前馈网络（Position-wise Feed-Forward Network，第 3.3 节）：**
   $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

4. **正弦/余弦位置编码（Sinusoidal Positional Encoding，第 3.5 节）：**
   $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

5. **残差连接与层归一化（Residual Connection & Layer Normalization，第 3.1 与 5.4 节）：**
   $$\text{Output} = \text{LayerNorm}\big(x + \text{Dropout}(\text{Sublayer}(x))\big)$$

6. **Noam 学习率调度（Noam Learning Rate Schedule，第 5.3 节）：**
   $$lrate = d_{\text{model}}^{-0.5} \cdot \min\left(step\_num^{-0.5},\ step\_num \cdot warmup\_steps^{-1.5}\right)$$

### 论文 Base 模型超参数配置

| 超参数 | Base 配置 | 论文章节 |
| :--- | :---: | :--- |
| Encoder / Decoder 层数 ($`N`$) | `6` | 第 3.1 节 |
| 模型隐层维度 ($`d_{\text{model}}`$) | `512` | 第 3.1 节 |
| 注意力头数 ($`h`$) | `8` | 第 3.2.2 节 |
| 每个头的 Key / Value 维度 ($`d_k = d_v`$) | `64` | 第 3.2.2 节 |
| 前馈网络中间层维度 ($`d_{ff}`$) | `2048` | 第 3.3 节 |
| Dropout 比率 ($`P_{\text{drop}}`$) | `0.1` | 第 5.4 节 |
| 标签平滑 (Label Smoothing, $`\epsilon_{ls}`$) | `0.1` | 第 5.4 节 |
| 优化器 (Optimizer) | Adam ($`\beta_1 = 0.9, \beta_2 = 0.98, \epsilon = 10^{-9}`$) | 第 5.3 节 |
| 预热步数（Warmup Steps） | `4000` | 第 5.3 节 |

---

## 项目结构

```text
Attention-is-All-You-Need/
├── notebook/                                                      # 10 节循序渐进的交互式教程
│   ├── Lecture_1_Embedding_and_Scaling.ipynb
│   ├── Lecture_2_Positional_Encoding.ipynb
│   ├── Lecture_3_Scaled_Dot-Product_Attention.ipynb
│   ├── Lecture_4_Masking_in_Attention.ipynb
│   ├── Lecture_5_Multi-Head_Attention.ipynb
│   ├── Lecture_6_Position-wise_Feed-Forward_Network.ipynb
│   ├── Lecture_7_Residual_Connection_Dropout_and_Layer_Normalization.ipynb
│   ├── Lecture_8_Combination_Encoder_Layer_and_Encoder_Stack.ipynb
│   ├── Lecture_9_Combination_Decoder_Layer_and_Decoder_Stack.ipynb
│   ├── Lecture_10_Transformer_and_Training_via_Paper.ipynb
│   └── vietnamese/                                                # 10 节教程的越南语版本
├── paper/                                                         # 论文原版 PDF 与提取插图
│   ├── article.pdf
│   └── figures/
│       ├── figure_1_transformer_architecture.png
│       ├── figure_2_attention.png
│       ├── figure_3_long_distance.png
│       ├── figure_4_anaphora.png
│       └── figure_5_structure.png
├── readme/
│   ├── README_cn.md
│   └── README_vi.md
├── src/                                                           # 模块化 PyTorch 源代码
│   ├── embeddings.py
│   ├── attention.py
│   ├── layers.py
│   ├── transformer.py
│   └── train_demo.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 10 节课程学习路径

每节 Notebook 均采用自底向上（与 Figure 1 数据流一致）的教学方式：
**生活类比 $\rightarrow$ 可手算的小例子 $\rightarrow$ 逐行 Python 代码 $\rightarrow$ 先写 `for` 循环再转为矩阵运算 $\rightarrow$ 论文依据 $\rightarrow$ 模块化 PyTorch `nn.Module`。**

| 序号 | Notebook | 核心主题 | 论文章节 | 对应源码模块 |
| :-: | :--- | :--- | :---: | :--- |
| 1 | [Lecture 1](../notebook/Lecture_1_Embedding_and_Scaling.ipynb) | Token Embedding 与 $\sqrt{d_{\text{model}}}$ 缩放 | 第 3.4 节 | `src/embeddings.py` |
| 2 | [Lecture 2](../notebook/Lecture_2_Positional_Encoding.ipynb) | 正弦/余弦位置编码与 Dropout | 第 3.5, 5.4 节 | `src/embeddings.py` |
| 3 | [Lecture 3](../notebook/Lecture_3_Scaled_Dot-Product_Attention.ipynb) | 缩放点积注意力（Scaled Dot-Product Attention） | 第 3.2, 3.2.1 节 | `src/attention.py` |
| 4 | [Lecture 4](../notebook/Lecture_4_Masking_in_Attention.ipynb) | Padding Mask 与 Causal（前瞻）Mask | 第 3.1, 3.2.3 节 | `src/attention.py` |
| 5 | [Lecture 5](../notebook/Lecture_5_Multi-Head_Attention.ipynb) | 多头注意力（`split_heads`, `combine_heads`） | 第 3.2.2 节 | `src/attention.py` |
| 6 | [Lecture 6](../notebook/Lecture_6_Position-wise_Feed-Forward_Network.ipynb) | 逐位置前馈网络（Position-wise FFN） | 第 3.3 节 | `src/layers.py` |
| 7 | [Lecture 7](../notebook/Lecture_7_Residual_Connection_Dropout_and_Layer_Normalization.ipynb) | 残差连接、Dropout 与层归一化（`Add & Norm`） | 第 3.1, 5.4 节 | `src/layers.py` |
| 8 | [Lecture 8](../notebook/Lecture_8_Combination_Encoder_Layer_and_Encoder_Stack.ipynb) | 组装 `EncoderLayer` 与 `Encoder` 堆叠 ($N=6$) | 第 3.1 节 | `src/layers.py`, `src/transformer.py` |
| 9 | [Lecture 9](../notebook/Lecture_9_Combination_Decoder_Layer_and_Decoder_Stack.ipynb) | 组装 `DecoderLayer`、Cross-Attention 与 `Decoder` 堆叠 ($N=6$) | 第 3.1, 3.2.3 节 | `src/layers.py`, `src/transformer.py` |
| 10 | [Lecture 10](../notebook/Lecture_10_Transformer_and_Training_via_Paper.ipynb) | 完整 `Transformer`、权重共享、Warmup 学习率、Label Smoothing 与 Copy Task 示例 | 第 3.4, 5.3, 5.4 节 | `src/transformer.py`, `src/train_demo.py` |

---

## 源码模块说明（`src/`）

- **[`src/embeddings.py`](../src/embeddings.py)**：
  - `TokenEmbedding`：可学习的词嵌入查找表，并乘以 $\sqrt{d_{\text{model}}}$。
  - `PositionalEncoding`：预计算正弦/余弦位置编码并通过 `register_buffer` 注册为非训练缓冲区，相加后施加 Dropout。
- **[`src/attention.py`](../src/attention.py)**：
  - `create_padding_mask` 与 `create_causal_mask`：生成 `<pad>` 掩码与下三角因果掩码。
  - `scaled_dot_product_attention`：计算 $\text{softmax}(QK^T / \sqrt{d_k})V$，支持将屏蔽位置置为 $-\infty$。
  - `MultiHeadAttention`：包含 `W_q`、`W_k`、`W_v`、`W_o` 四个线性投影层以及 `split_heads` / `combine_heads`，同时支持 Self-Attention 与 Cross-Attention。
- **[`src/layers.py`](../src/layers.py)**：
  - `PositionwiseFeedForward`：两层线性变换加 ReLU 激活（`d_model -> d_ff -> d_model`）。
  - `AddAndNorm`：遵循原论文的 Post-LN 残差模块 `LayerNorm(x + Dropout(Sublayer(x)))`。
  - `EncoderLayer` 与 `DecoderLayer`：单层编码器（2 个子层）与单层解码器（含 Cross-Attention 的 3 个子层）。
- **[`src/transformer.py`](../src/transformer.py)**：
  - `Encoder`、`Decoder` 与完整 `Transformer`：自动生成 `src_mask` 与 `tgt_mask`（`make_masks`）、顶部输出投影层 `output_linear`，以及可选的三处权重共享（`share_weights=True`）。
- **[`src/train_demo.py`](../src/train_demo.py)**：
  - `compute_noam_lr`：线性预热后按 $step^{-0.5}$ 衰减的学习率调度（公式 3）。
  - `greedy_decode`：自回归贪心解码推理循环。
  - `run_tiny_demo`：自包含的小型 **Copy Task** 训练脚本，端到端验证模型训练与推理效果。

---

## 安装与运行

### 1. 克隆仓库
```bash
git clone https://github.com/hoangquan-ai/Attention-is-All-You-Need.git
cd Attention-is-All-You-Need
```

### 2. 创建虚拟环境并安装依赖
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows 系统: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. 运行端到端训练与推理示例
```bash
python src/train_demo.py
```
该脚本将使用 Adam ($`\beta_1 = 0.9, \beta_2 = 0.98, \epsilon = 10^{-9}`$)、Noam Warmup 学习率调度和 Label Smoothing ($`\epsilon_{ls} = 0.1`$) 在 **Copy Task** 上训练一个小型 Transformer，并通过 `greedy_decode` 验证预测结果。

### 4. 学习交互式 Notebook
使用 Jupyter 或 VS Code 打开 [`notebook/`](../notebook/) 目录下的教程（按顺序从 `Lecture_1_Embedding_and_Scaling.ipynb` 学习至 `Lecture_10_Transformer_and_Training_via_Paper.ipynb`）。

---

## 快速使用示例

```python
import sys
sys.path.append("src")

import torch
from transformer import Transformer

# 按论文 Base 配置初始化 Transformer
model = Transformer(
    src_vocab_size=37000,
    tgt_vocab_size=37000,
    d_model=512,
    num_layers=6,
    num_heads=8,
    d_ff=2048,
    dropout=0.1,
    pad_id=0,
    share_weights=True,
)

# 构造示例 batch：2 个句子，源序列长度 10，目标序列长度 8
src_tokens = torch.randint(1, 37000, (2, 10))
tgt_tokens = torch.randint(1, 37000, (2, 8))

logits = model(src_tokens, tgt_tokens)
print(logits.shape)  # torch.Size([2, 8, 37000])
```

---

## 引用与许可证

如果你在研究或项目中引用了原论文：

```bibtex
@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {30},
  year      = {2017}
}
```

本项目基于 **MIT License** 开源 —— 详情请参阅 [`LICENSE`](../LICENSE)。
