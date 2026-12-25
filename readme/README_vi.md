# Attention Is All You Need

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
[![arXiv](https://img.shields.io/badge/arXiv-1706.03762-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/1706.03762)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](../LICENSE)

[English](../README.md) | **Tiếng Việt** | [中文](README_cn.md)

Repository này cung cấp bản cài đặt kiến trúc **Transformer** từ đầu bằng PyTorch (sạch, module hóa, dễ đọc cho mức độ beginner $\rightarrow$ intermediate) dựa sát theo bài báo kinh điển **["Attention Is All You Need"](../paper/article.pdf)** (Vaswani et al., NeurIPS 2017), đi kèm **10 bài giảng Jupyter Notebook từng bước** giúp hiểu rõ bản chất toán học và nguyên lý hoạt động bên trong của từng thành phần.

---

## Mục lục

- [Giới thiệu bài báo](#giới-thiệu-bài-báo)
- [Tổng quan kiến trúc Transformer](#tổng-quan-kiến-trúc-transformer)
- [Cấu trúc thư mục dự án](#cấu-trúc-thư-mục-dự-án)
- [Lộ trình 10 bài giảng (Notebooks)](#lộ-trình-10-bài-giảng-notebooks)
- [Chi tiết các module mã nguồn (`src/`)](#chi-tiết-các-module-mã-nguồn-src)
- [Hướng dẫn cài đặt & sử dụng](#hướng-dẫn-cài-đặt--sử-dụng)
- [Ví dụ sử dụng nhanh](#ví-dụ-sử-dụng-nhanh)
- [Trích dẫn & Giấy phép](#trích-dẫn--giấy-phép)

---

## Giới thiệu bài báo

Bài báo **"Attention Is All You Need"** (Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin — *NIPS 2017*) giới thiệu **Transformer** — kiến trúc biến đổi chuỗi (*sequence transduction*) đầu tiên dựa **hoàn toàn vào cơ chế Attention**, loại bỏ hoàn toàn mạng hồi quy (RNN/LSTM) và mạng tích chập (CNN).

### Những đột phá cốt lõi của Transformer
- **Song song hóa vượt trội:** Khác với RNN phải xử lý tuần tự từng từ trong $O(n)$ bước, Self-Attention liên kết tất cả các vị trí chỉ trong $O(1)$ phép toán tuần tự.
- **Đường truyền phụ thuộc xa ngắn nhất:** Độ dài đường đi tối đa (*maximum path length*) giữa hai vị trí bất kỳ trong câu là $`O(1)`$, giúp học các mối quan hệ xa dễ dàng hơn nhiều so với RNN ($`O(n)`$) và CNN ($`O(\log_k n)`$).
- **Hiệu năng vượt trội với chi phí thấp:** Đạt **28.4 BLEU** trên tập WMT 2014 Anh–Đức và **41.8 BLEU** trên tập WMT 2014 Anh–Pháp với chi phí huấn luyện chỉ bằng một phần nhỏ các mô hình *state-of-the-art* trước đó.

Bản PDF gốc của bài báo nằm tại [`paper/article.pdf`](../paper/article.pdf), cùng các hình vẽ trích xuất nguyên gốc trong [`paper/figures/`](../paper/figures/).

---

## Tổng quan kiến trúc Transformer

<p align="center">
  <img src="../paper/figures/figure_1_transformer_architecture.png" alt="Kiến trúc mô hình Transformer" width="380" />
</p>
<p align="center"><em>Figure 1: Kiến trúc Encoder–Decoder của Transformer (Vaswani et al., 2017).</em></p>

<p align="center">
  <img src="../paper/figures/figure_2_attention.png" alt="Scaled Dot-Product Attention và Multi-Head Attention" width="540" />
</p>
<p align="center"><em>Figure 2: (Trái) Scaled Dot-Product Attention. (Phải) Multi-Head Attention.</em></p>

### Các công thức cốt lõi được cài đặt

1. **Scaled Dot-Product Attention (Mục 3.2.1):**
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

2. **Multi-Head Attention (Mục 3.2.2):**
   $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O, \quad \text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

3. **Position-wise Feed-Forward Network (Mục 3.3):**
   $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

4. **Sinusoidal Positional Encoding (Mục 3.5):**
   $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

5. **Residual Connection & Layer Normalization (Mục 3.1 & 5.4):**
   $$\text{Output} = \text{LayerNorm}\big(x + \text{Dropout}(\text{Sublayer}(x))\big)$$

6. **Lịch điều chỉnh Learning Rate — Noam Warmup (Mục 5.3):**
   $$lrate = d_{\text{model}}^{-0.5} \cdot \min\left(step\_num^{-0.5},\ step\_num \cdot warmup\_steps^{-1.5}\right)$$

### Siêu tham số cấu hình Base Model trong bài báo

| Siêu tham số | Giá trị Base | Tham chiếu trong Paper |
| :--- | :---: | :--- |
| Số tầng Encoder / Decoder ($`N`$) | `6` | Mục 3.1 |
| Chiều vector biểu diễn ($`d_{\text{model}}`$) | `512` | Mục 3.1 |
| Số Attention Heads ($`h`$) | `8` | Mục 3.2.2 |
| Chiều mỗi head ($`d_k = d_v`$) | `64` | Mục 3.2.2 |
| Chiều tầng ẩn Feed-Forward ($`d_{ff}`$) | `2048` | Mục 3.3 |
| Tỷ lệ Dropout ($`P_{\text{drop}}`$) | `0.1` | Mục 5.4 |
| Label Smoothing ($`\epsilon_{ls}`$) | `0.1` | Mục 5.4 |
| Bộ tối ưu (Optimizer) | Adam ($`\beta_1 = 0.9, \beta_2 = 0.98, \epsilon = 10^{-9}`$) | Mục 5.3 |
| Số bước Warmup | `4000` | Mục 5.3 |

---

## Cấu trúc thư mục dự án

```text
Attention-is-All-You-Need/
├── notebook/                                                      # 10 bài giảng Jupyter Notebook từng bước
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
│   └── vietnamese/                                                # Phiên bản tiếng Việt của 10 bài giảng
├── paper/                                                         # File PDF gốc và các hình vẽ trích xuất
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
├── src/                                                           # Mã nguồn PyTorch đã module hóa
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

## Lộ trình 10 bài giảng (Notebooks)

Mỗi notebook được xây dựng theo quy trình sư phạm từ dưới lên (theo đúng dòng dữ liệu của Figure 1):
**Ví dụ đời thường $\rightarrow$ Ví dụ nhỏ tính tay $\rightarrow$ Gõ từng dòng Python $\rightarrow$ Vòng lặp `for` trước khi nhân ma trận $\rightarrow$ Dẫn chứng từ paper $\rightarrow$ Class PyTorch hoàn chỉnh.**

| STT | Notebook | Nội dung chính | Mục trong Paper | Module tương ứng |
| :-: | :--- | :--- | :---: | :--- |
| 1 | [Lecture 1](../notebook/vietnamese/Lecture_1_Embedding_and_Scaling_vi.ipynb) | Token Embedding & nhân tỷ lệ $\sqrt{d_{\text{model}}}$ | Mục 3.4 | `src/embeddings.py` |
| 2 | [Lecture 2](../notebook/vietnamese/Lecture_2_Positional_Encoding_vi.ipynb) | Mã hóa vị trí Sin/Cos & Dropout | Mục 3.5, 5.4 | `src/embeddings.py` |
| 3 | [Lecture 3](../notebook/vietnamese/Lecture_3_Scaled_Dot-Product_Attention_vi.ipynb) | Scaled Dot-Product Attention | Mục 3.2, 3.2.1 | `src/attention.py` |
| 4 | [Lecture 4](../notebook/vietnamese/Lecture_4_Masking_in_Attention_vi.ipynb) | Padding Mask & Causal (Look-ahead) Mask | Mục 3.1, 3.2.3 | `src/attention.py` |
| 5 | [Lecture 5](../notebook/vietnamese/Lecture_5_Multi-Head_Attention_vi.ipynb) | Multi-Head Attention (`split_heads`, `combine_heads`) | Mục 3.2.2 | `src/attention.py` |
| 6 | [Lecture 6](../notebook/vietnamese/Lecture_6_Position-wise_Feed-Forward_Network_vi.ipynb) | Position-wise Feed-Forward Network | Mục 3.3 | `src/layers.py` |
| 7 | [Lecture 7](../notebook/vietnamese/Lecture_7_Residual_Connection_Dropout_and_Layer_Normalization_vi.ipynb) | Residual Connection, Dropout & Layer Normalization (`Add & Norm`) | Mục 3.1, 5.4 | `src/layers.py` |
| 8 | [Lecture 8](../notebook/vietnamese/Lecture_8_Combination_Encoder_Layer_and_Encoder_Stack_vi.ipynb) | Lắp ráp `EncoderLayer` & `Encoder` Stack ($N=6$) | Mục 3.1 | `src/layers.py`, `src/transformer.py` |
| 9 | [Lecture 9](../notebook/vietnamese/Lecture_9_Combination_Decoder_Layer_and_Decoder_Stack_vi.ipynb) | Lắp ráp `DecoderLayer`, Cross-Attention & `Decoder` Stack ($N=6$) | Mục 3.1, 3.2.3 | `src/layers.py`, `src/transformer.py` |
| 10 | [Lecture 10](../notebook/vietnamese/Lecture_10_Transformer_and_Training_via_Paper_vi.ipynb) | Ghép toàn bộ `Transformer`, Weight Sharing, Warmup LR, Label Smoothing & Demo | Mục 3.4, 5.3, 5.4 | `src/transformer.py`, `src/train_demo.py` |

---

## Chi tiết các module mã nguồn (`src/`)

- **[`src/embeddings.py`](../src/embeddings.py)**:
  - `TokenEmbedding`: Chuyển token ID sang vector học được và nhân với $\sqrt{d_{\text{model}}}$.
  - `PositionalEncoding`: Tính sẵn bảng Sin/Cos cố định lưu trong `register_buffer`, cộng vào embedding và áp dụng Dropout.
- **[`src/attention.py`](../src/attention.py)**:
  - `create_padding_mask` & `create_causal_mask`: Tạo mặt nạ che `<pad>` và mặt nạ tam giác dưới che tương lai.
  - `scaled_dot_product_attention`: Tính $\text{softmax}(QK^T / \sqrt{d_k})V$ hỗ trợ masking bằng $-\infty$.
  - `MultiHeadAttention`: 4 phép chiếu tuyến tính (`W_q`, `W_k`, `W_v`, `W_o`) cùng `split_heads` / `combine_heads`, dùng chung cho cả Self-Attention và Cross-Attention.
- **[`src/layers.py`](../src/layers.py)**:
  - `PositionwiseFeedForward`: Hai tầng Linear kèm ReLU (`d_model -> d_ff -> d_model`).
  - `AddAndNorm`: Khối Post-LN `LayerNorm(x + Dropout(Sublayer(x)))`.
  - `EncoderLayer` & `DecoderLayer`: Một tầng Encoder (2 sub-layers) và một tầng Decoder (3 sub-layers có Cross-Attention).
- **[`src/transformer.py`](../src/transformer.py)**:
  - `Encoder`, `Decoder`, và class `Transformer` hoàn chỉnh: tự động tạo `src_mask` & `tgt_mask` (`make_masks`), tầng chiếu đầu ra `output_linear`, và tùy chọn dùng chung trọng số 3 tầng (`share_weights=True`).
- **[`src/train_demo.py`](../src/train_demo.py)**:
  - `compute_noam_lr`: Lịch tăng tuyến tính warmup rồi giảm theo $step^{-0.5}$ (Công thức 3).
  - `greedy_decode`: Suy luận tự hồi quy (*auto-regressive*) chọn từ có xác suất cao nhất ở từng bước.
  - `run_tiny_demo`: Bài test huấn luyện nhỏ (**Copy Task**) giúp kiểm chứng Transformer học và dự đoán từ đầu đến cuối.

---

## Hướng dẫn cài đặt & sử dụng

### 1. Clone repository
```bash
git clone https://github.com/hoangquan-ai/Attention-is-All-You-Need.git
cd Attention-is-All-You-Need
```

### 2. Tạo môi trường ảo và cài đặt thư viện
```bash
python3 -m venv .venv
source .venv/bin/activate   # Trên Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Chạy thử demo huấn luyện & suy luận
```bash
python src/train_demo.py
```
Script sẽ huấn luyện một mô hình Transformer nhỏ trên bài toán **Copy Task** sử dụng Adam ($`\beta_1 = 0.9, \beta_2 = 0.98, \epsilon = 10^{-9}`$), Noam warmup learning rate và Label Smoothing ($`\epsilon_{ls} = 0.1`$), sau đó chạy `greedy_decode` để kiểm tra kết quả dự đoán.

### 4. Học qua các Jupyter Notebooks
Mở lần lượt các notebook tiếng Việt trong thư mục [`notebook/vietnamese/`](../notebook/vietnamese/) (hoặc bản tiếng Anh tại [`notebook/`](../notebook/)) bằng Jupyter hoặc VS Code, bắt đầu từ Lecture 1 đến Lecture 10.

---

## Ví dụ sử dụng nhanh

```python
import sys
sys.path.append("src")

import torch
from transformer import Transformer

# Khởi tạo Transformer với cấu hình Base theo bài báo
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

# Batch mẫu: 2 câu, câu nguồn dài 10 token, câu đích dài 8 token
src_tokens = torch.randint(1, 37000, (2, 10))
tgt_tokens = torch.randint(1, 37000, (2, 8))

logits = model(src_tokens, tgt_tokens)
print(logits.shape)  # torch.Size([2, 8, 37000])
```

---

## Trích dẫn & Giấy phép

Nếu bạn trích dẫn bài báo gốc:

```bibtex
@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {30},
  year      = {2017}
}
```

Dự án này được phát hành theo giấy phép **MIT License** — xem chi tiết tại [`LICENSE`](../LICENSE).
