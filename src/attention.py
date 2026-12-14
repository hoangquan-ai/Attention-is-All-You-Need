"""
Lectures 3, 4 & 5: Masking, Scaled Dot-Product Attention and Multi-Head Attention.
Paper reference "Attention Is All You Need":
- Section 3.2.1 (Scaled Dot-Product Attention): equation (1) & Footnote 4
- Section 3.2.2 (Multi-Head Attention): h = 8, d_k = d_v = d_model / h = 64
- Section 3.2.3 (Applications of Attention): masking with -inf before Softmax
"""

import math
import torch
import torch.nn as nn


def create_padding_mask(token_ids, pad_id=0):
    """
    Create a Padding Mask: True (1) is a real token, False (0) is <pad>.
    token_ids shape: (batch_size, seq_len)
    returns shape:   (batch_size, 1, seq_len)
    """
    mask = (token_ids != pad_id).unsqueeze(1)
    return mask


def create_causal_mask(seq_len, device=None):
    """
    Create a lower-triangular Causal (Look-ahead) Mask:
    True (1) means allowed to attend (j <= i), False (0) means future (masked).
    returns shape: (1, seq_len, seq_len)
    """
    ones = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
    mask = torch.tril(ones).unsqueeze(0)
    return mask


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d_k)) * V
    Q:    (batch_size, ..., seq_len_q, d_k)
    K:    (batch_size, ..., seq_len_k, d_k)
    V:    (batch_size, ..., seq_len_k, d_v)
    mask: tensor broadcastable to scores; 0/False entries are set to -inf
    """
    d_k = Q.size(-1)

    # 1. Compute similarity scores Q * K^T, then divide by sqrt(d_k)
    K_transposed = K.transpose(-2, -1)
    scores = torch.matmul(Q, K_transposed) / math.sqrt(d_k)

    # 2. Apply the mask (if any) before Softmax
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    # 3. Softmax over each row (last dimension)
    weights = torch.softmax(scores, dim=-1)

    # 4. Weighted sum of V
    output = torch.matmul(weights, V)
    return output, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 4 linear projection layers as in Figure 2 (right)
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        # (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.d_k)
        x = x.transpose(1, 2)
        return x

    def combine_heads(self, x):
        # (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        batch_size, _, seq_len, _ = x.size()
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, seq_len, self.d_model)
        return x

    def forward(self, query, key, value, mask=None):
        # 1. Linear projections of Q, K, V
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 2. Split into num_heads running in parallel
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # If the mask is 3D (batch, seq_q, seq_k), add head dim = 1 -> 4D
        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)

        # 3. Scaled Dot-Product Attention in parallel over all heads
        attn_output, _ = scaled_dot_product_attention(Q, K, V, mask)

        # 4. Concatenate the heads and project through W_o
        concat_output = self.combine_heads(attn_output)
        output = self.W_o(concat_output)
        return output
