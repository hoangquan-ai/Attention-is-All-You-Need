import math
import torch

def create_padding_mask(token_ids, pad_id=0):
    # token_ids shape: (batch_size, seq_len)
    # returns shape:   (batch_size, 1, seq_len) -> 1 is a real word, 0 is <pad>
    mask = (token_ids != pad_id).unsqueeze(1)
    return mask

def create_causal_mask(seq_len):
    # returns shape: (1, seq_len, seq_len) -> lower triangle = 1, upper = 0
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool)).unsqueeze(dim=0)
    return mask

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q:    (batch_size, ..., seq_len_q, d_k)
    K:    (batch_size, ..., seq_len_k, d_k)
    V:    (batch_size, ..., seq_len_k, d_v)
    mask: tensor with the same shape as (or broadcastable to) scores; 0/False means hidden
    """
    d_k = Q.size(-1)

    # Compute scores = Q * K^T / sqrt(d_k)
    K_transposed = K.transpose(-2, -1)
    scores = torch.matmul(Q, K_transposed) / math.sqrt(d_k)

    # Apply the mask (if any) before softmax
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    # Softmax over each row
    weights = torch.softmax(scores, dim=-1)

    # Weighted sum of v
    output = torch.matmul(weights, V)

    return output, weights