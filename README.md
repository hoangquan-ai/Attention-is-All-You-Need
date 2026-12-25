# Attention Is All You Need

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
[![arXiv](https://img.shields.io/badge/arXiv-1706.03762-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/1706.03762)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

**English** | [Tiếng Việt](readme/README_vi.md) | [中文](readme/README_cn.md)

A clean, modular, beginner-to-intermediate PyTorch implementation of the **Transformer** architecture from the seminal paper **["Attention Is All You Need"](paper/article.pdf)** (Vaswani et al., NeurIPS 2017), accompanied by **10 step-by-step Jupyter Notebook lectures** that build every component from the ground up.

---

## Table of Contents

- [About the Paper](#about-the-paper)
- [Architecture Overview](#architecture-overview)
- [Repository Structure](#repository-structure)
- [10-Lecture Learning Path](#10-lecture-learning-path)
- [Source Code Modules (`src/`)](#source-code-modules-src)
- [Getting Started](#getting-started)
- [Quick Usage](#quick-usage)
- [Citation & License](#citation--license)

---

## About the Paper

**"Attention Is All You Need"** (Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin — *NIPS 2017*) introduced the **Transformer**, the first sequence transduction architecture relying **solely on attention mechanisms**, dispensing with recurrence (RNN/LSTM) and convolutions (CNN) entirely.

### Why Transformer?
- **Massive Parallelization:** Unlike RNNs which process tokens sequentially in $O(n)$ steps, Self-Attention connects all positions in $O(1)$ sequential operations.
- **Short Long-Range Dependency Paths:** The maximum path length between any two positions in a sequence is $`O(1)`$, making long-range dependencies much easier to learn than in RNNs ($`O(n)`$) or CNNs ($`O(\log_k n)`$).
- **Strong Empirical Results:** Achieved **28.4 BLEU** on WMT 2014 English-to-German and **41.8 BLEU** on WMT 2014 English-to-French at a fraction of the training cost of prior state-of-the-art models.

The original PDF is included at [`paper/article.pdf`](paper/article.pdf), along with cropped figures in [`paper/figures/`](paper/figures/).

---

## Architecture Overview

<p align="center">
  <img src="paper/figures/figure_1_transformer_architecture.png" alt="The Transformer - Model Architecture" width="380" />
</p>
<p align="center"><em>Figure 1: The Transformer encoder-decoder architecture (Vaswani et al., 2017).</em></p>

<p align="center">
  <img src="paper/figures/figure_2_attention.png" alt="Scaled Dot-Product Attention and Multi-Head Attention" width="540" />
</p>
<p align="center"><em>Figure 2: (Left) Scaled Dot-Product Attention. (Right) Multi-Head Attention.</em></p>

### Core Equations Implemented

1. **Scaled Dot-Product Attention (Section 3.2.1):**
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

2. **Multi-Head Attention (Section 3.2.2):**
   $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O, \quad \text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

3. **Position-wise Feed-Forward Network (Section 3.3):**
   $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

4. **Sinusoidal Positional Encoding (Section 3.5):**
   $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

5. **Residual Connection & Layer Normalization (Section 3.1 & 5.4):**
   $$\text{Output} = \text{LayerNorm}\big(x + \text{Dropout}(\text{Sublayer}(x))\big)$$

6. **Noam Learning Rate Schedule (Section 5.3):**
   $$lrate = d_{\text{model}}^{-0.5} \cdot \min\left(step\_num^{-0.5},\ step\_num \cdot warmup\_steps^{-1.5}\right)$$

### Paper Base Model Hyperparameters

| Hyperparameter | Base Value | Paper Section |
| :--- | :---: | :--- |
| Encoder / Decoder layers ($`N`$) | `6` | Section 3.1 |
| Model dimension ($`d_{\text{model}}`$) | `512` | Section 3.1 |
| Attention heads ($`h`$) | `8` | Section 3.2.2 |
| Key / Value dimension ($`d_k = d_v`$) | `64` | Section 3.2.2 |
| Feed-Forward inner dimension ($`d_{ff}`$) | `2048` | Section 3.3 |
| Dropout rate ($`P_{\text{drop}}`$) | `0.1` | Section 5.4 |
| Label smoothing ($`\epsilon_{ls}`$) | `0.1` | Section 5.4 |
| Optimizer | Adam ($`\beta_1 = 0.9, \beta_2 = 0.98, \epsilon = 10^{-9}`$) | Section 5.3 |
| Warmup steps | `4000` | Section 5.3 |

---

## Repository Structure

```text
Attention-is-All-You-Need/
├── notebook/                                                      # 10 step-by-step interactive lectures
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
│   └── vietnamese/                                                # Vietnamese versions of the 10 lectures
├── paper/                                                         # Paper PDF and extracted figures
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
├── src/                                                           # Modular PyTorch implementation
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

## 10-Lecture Learning Path

Each notebook follows a bottom-up pedagogical workflow designed for deep understanding:
**Real-world intuition $\rightarrow$ Hand-calculated toy example $\rightarrow$ Line-by-line Python $\rightarrow$ Plain loops before matrix ops $\rightarrow$ Evidence from the paper $\rightarrow$ Clean PyTorch `nn.Module`.**

| # | Notebook | Topic | Paper Section | Module |
| :-: | :--- | :--- | :---: | :--- |
| 1 | [Lecture 1](notebook/Lecture_1_Embedding_and_Scaling.ipynb) | Token Embedding & Scaling by $\sqrt{d_{\text{model}}}$ | Sec. 3.4 | `src/embeddings.py` |
| 2 | [Lecture 2](notebook/Lecture_2_Positional_Encoding.ipynb) | Sinusoidal Positional Encoding & Dropout | Sec. 3.5, 5.4 | `src/embeddings.py` |
| 3 | [Lecture 3](notebook/Lecture_3_Scaled_Dot-Product_Attention.ipynb) | Scaled Dot-Product Attention | Sec. 3.2, 3.2.1 | `src/attention.py` |
| 4 | [Lecture 4](notebook/Lecture_4_Masking_in_Attention.ipynb) | Padding Mask & Causal (Look-ahead) Mask | Sec. 3.1, 3.2.3 | `src/attention.py` |
| 5 | [Lecture 5](notebook/Lecture_5_Multi-Head_Attention.ipynb) | Multi-Head Attention (`split_heads`, `combine_heads`) | Sec. 3.2.2 | `src/attention.py` |
| 6 | [Lecture 6](notebook/Lecture_6_Position-wise_Feed-Forward_Network.ipynb) | Position-wise Feed-Forward Network | Sec. 3.3 | `src/layers.py` |
| 7 | [Lecture 7](notebook/Lecture_7_Residual_Connection_Dropout_and_Layer_Normalization.ipynb) | Residual Connection, Dropout & Layer Normalization (`Add & Norm`) | Sec. 3.1, 5.4 | `src/layers.py` |
| 8 | [Lecture 8](notebook/Lecture_8_Combination_Encoder_Layer_and_Encoder_Stack.ipynb) | `EncoderLayer` & `Encoder` Stack ($N=6$) | Sec. 3.1 | `src/layers.py`, `src/transformer.py` |
| 9 | [Lecture 9](notebook/Lecture_9_Combination_Decoder_Layer_and_Decoder_Stack.ipynb) | `DecoderLayer`, Cross-Attention & `Decoder` Stack ($N=6$) | Sec. 3.1, 3.2.3 | `src/layers.py`, `src/transformer.py` |
| 10 | [Lecture 10](notebook/Lecture_10_Transformer_and_Training_via_Paper.ipynb) | Full `Transformer`, Weight Sharing, Warmup LR, Label Smoothing & Copy-Task Demo | Sec. 3.4, 5.3, 5.4 | `src/transformer.py`, `src/train_demo.py` |

---

## Source Code Modules (`src/`)

- **[`src/embeddings.py`](src/embeddings.py)**:
  - `TokenEmbedding`: Learned token lookup table scaled by $\sqrt{d_{\text{model}}}$.
  - `PositionalEncoding`: Precomputed sinusoidal positional encodings registered as a non-trainable buffer + dropout.
- **[`src/attention.py`](src/attention.py)**:
  - `create_padding_mask` & `create_causal_mask`: Boolean masks for `<pad>` tokens and auto-regressive decoding.
  - `scaled_dot_product_attention`: Computes $\text{softmax}(QK^T / \sqrt{d_k})V$ with optional masking (`-inf`).
  - `MultiHeadAttention`: Parallel multi-head projections (`W_q`, `W_k`, `W_v`, `W_o`) usable for both Self-Attention and Cross-Attention.
- **[`src/layers.py`](src/layers.py)**:
  - `PositionwiseFeedForward`: Two linear layers with ReLU (`d_model -> d_ff -> d_model`).
  - `AddAndNorm`: Post-LN residual block `LayerNorm(x + Dropout(Sublayer(x)))`.
  - `EncoderLayer` & `DecoderLayer`: Single encoder (2 sub-layers) and decoder (3 sub-layers including Cross-Attention) blocks.
- **[`src/transformer.py`](src/transformer.py)**:
  - `Encoder`, `Decoder`, and full `Transformer` with automatic mask creation (`make_masks`), output projection (`output_linear`), and optional 3-way weight sharing (`share_weights=True`).
- **[`src/train_demo.py`](src/train_demo.py)**:
  - `compute_noam_lr`: Warmup + inverse square-root decay learning rate schedule (Equation 3).
  - `greedy_decode`: Auto-regressive greedy decoding loop for inference.
  - `run_tiny_demo`: Self-contained toy **Copy Task** training script verifying end-to-end training and decoding.

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/hoangquan-ai/Attention-is-All-You-Need.git
cd Attention-is-All-You-Need
```

### 2. Create a virtual environment and install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the end-to-end training demo
```bash
python src/train_demo.py
```
This trains a compact Transformer on a synthetic **Copy Task** using Adam ($`\beta_1 = 0.9, \beta_2 = 0.98, \epsilon = 10^{-9}`$), Noam warmup learning rate, and label smoothing ($`\epsilon_{ls} = 0.1`$), then runs `greedy_decode` to verify the predicted sequence.

### 4. Follow the interactive notebooks
Open any notebook in [`notebook/`](notebook/) with Jupyter or VS Code (starting from `Lecture_1_Embedding_and_Scaling.ipynb` through `Lecture_10_Transformer_and_Training_via_Paper.ipynb`).

---

## Quick Usage

```python
import sys
sys.path.append("src")

import torch
from transformer import Transformer

# Instantiate the Transformer (base paper config)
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

# Dummy batch: 2 sentences, source length 10, target length 8
src_tokens = torch.randint(1, 37000, (2, 10))
tgt_tokens = torch.randint(1, 37000, (2, 8))

logits = model(src_tokens, tgt_tokens)
print(logits.shape)  # torch.Size([2, 8, 37000])
```

---

## Citation & License

If you reference the original paper:

```bibtex
@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {30},
  year      = {2017}
}
```

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.
