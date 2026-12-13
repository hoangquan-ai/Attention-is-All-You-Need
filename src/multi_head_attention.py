import math
import torch
import torch.nn as nn
from attention import scaled_dot_product_attention

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        # d_model must be divisible by num_heads (e.g. 512 / 8 = 64)
        assert d_model % num_heads == 0 , "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 4 Linear layers exactly as in Figure 2 (right)
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        # Convert from (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.d_k)
        x = x.transpose(1, 2)
        return x

    def combine_heads(self, x):
        # Convert back from (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        batch_size, _, seq_len, _ = x.size()
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, seq_len, self.d_model)
        return x

    def forward(self, query, key, value, mask=None):
        # Note: takes (query, key, value) separately so it works for BOTH Self-Attention
        # (query=key=value=x) and Cross-Attention (query=decoder, key=value=encoder)!

        # Linear projections of Q, K, V
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # Split into num_heads running in parallel
        Q = self.split_heads(Q) # (batch, num_heads, seq_len_q, d_k)
        K = self.split_heads(K) # (batch, num_heads, seq_len_k, d_k)
        V = self.split_heads(V) # (batch, num_heads, seq_len_k, d_k)

        # If the mask is 3D (batch, seq_q, seq_k), add a num_heads = 1 dimension
        # so the same mask is shared by all heads: (batch, 1, seq_q, seq_k)
        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(dim=1)
        
        # Run Scaled Dot-Product Attention in parallel on all heads
        attention_output, attention_weights = scaled_dot_product_attention(Q, K, V, mask)

        # Concatenate the heads back to (batch, seq_len, d_model)
        concat_output = self.combine_heads(attention_output)

        # The final linear projection W_o
        output = self.W_o(concat_output)
        return output