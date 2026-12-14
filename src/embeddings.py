"""
Lectures 1 & 2: Token Embedding and Positional Encoding.
Paper reference "Attention Is All You Need":
- Section 3.4 (Embeddings and Softmax): multiply embedding weights by sqrt(d_model)
- Section 3.5 (Positional Encoding): Sin / Cos formulas
- Section 5.4 (Residual Dropout): apply dropout to the sum (embedding + positional encoding)
"""

import math
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

    def forward(self, token_ids):
        # token_ids shape: (batch_size, seq_len)
        # output shape:    (batch_size, seq_len, d_model)
        raw_embeddings = self.embedding(token_ids)
        scaled_embeddings = raw_embeddings * math.sqrt(self.d_model)
        return scaled_embeddings


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create a fixed PE table of size (max_len, d_model)
        pe = torch.zeros(max_len, d_model)

        # Position column vector: [[0], [1], ..., [max_len - 1]], shape (max_len, 1)
        positions = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # Even column indices: [0, 2, 4, ...]
        even_indices = torch.arange(0, d_model, 2, dtype=torch.float)

        # Denominator per Section 3.5: 10000^(2i / d_model)
        denominators = torch.pow(10000.0, even_indices / d_model)

        angles = positions / denominators
        pe[:, 0::2] = torch.sin(angles)   # Even columns: sin
        pe[:, 1::2] = torch.cos(angles)   # Odd columns:  cos

        # Add a batch dimension at the front -> shape (1, max_len, d_model)
        pe = pe.unsqueeze(0)

        # Store as a buffer: not updated during training, but moves with the model to GPU
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        seq_len = x.size(1)

        # Slice the first seq_len positions and add them to x
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)
