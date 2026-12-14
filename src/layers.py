"""
Lectures 6, 7, 8 & 9: FFN, Add & Norm, EncoderLayer and DecoderLayer.
Paper reference "Attention Is All You Need":
- Section 3.1 (Encoder and Decoder Stacks): LayerNorm(x + Sublayer(x))
- Section 3.3 (Position-wise Feed-Forward Networks): FFN(x) = max(0, xW1 + b1)W2 + b2
- Section 5.4 (Residual Dropout): apply dropout before adding to x and normalizing
"""

import torch.nn as nn
from attention import MultiHeadAttention


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        hidden = self.linear1(x)       # (batch_size, seq_len, d_ff)
        hidden = self.relu(hidden)     # (batch_size, seq_len, d_ff)
        output = self.linear2(hidden)  # (batch_size, seq_len, d_model)
        return output


class AddAndNorm(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, sublayer_output):
        # Per Section 3.1 & Section 5.4: LayerNorm(x + Dropout(Sublayer(x)))
        return self.norm(x + self.dropout(sublayer_output))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.add_norm_1 = AddAndNorm(d_model, dropout)

        self.ffn = PositionwiseFeedForward(d_model, d_ff)
        self.add_norm_2 = AddAndNorm(d_model, dropout)

    def forward(self, x, src_mask=None):
        # Sub-layer 1: Multi-Head Self-Attention (Q = K = V = x)
        attn_output = self.self_attn(query=x, key=x, value=x, mask=src_mask)
        x = self.add_norm_1(x, attn_output)

        # Sub-layer 2: Position-wise Feed-Forward
        ffn_output = self.ffn(x)
        x = self.add_norm_2(x, ffn_output)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # Sub-layer 1: Masked Self-Attention
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.add_norm_1 = AddAndNorm(d_model, dropout)

        # Sub-layer 2: Cross-Attention (Q from Decoder, K & V from Encoder)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.add_norm_2 = AddAndNorm(d_model, dropout)

        # Sub-layer 3: Position-wise Feed-Forward
        self.ffn = PositionwiseFeedForward(d_model, d_ff)
        self.add_norm_3 = AddAndNorm(d_model, dropout)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        # 1. Masked Self-Attention (the target sentence attends to its own past)
        attn1_out = self.self_attn(query=x, key=x, value=x, mask=tgt_mask)
        x = self.add_norm_1(x, attn1_out)

        # 2. Cross-Attention (the target sentence attends to the source sentence from the Encoder)
        attn2_out = self.cross_attn(
            query=x,
            key=enc_output,
            value=enc_output,
            mask=src_mask,
        )
        x = self.add_norm_2(x, attn2_out)

        # 3. Position-wise Feed-Forward
        ffn_out = self.ffn(x)
        x = self.add_norm_3(x, ffn_out)
        return x
