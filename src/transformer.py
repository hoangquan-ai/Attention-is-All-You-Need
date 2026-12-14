"""
Lectures 8, 9 & 10: Encoder, Decoder and the complete Transformer architecture.
Paper reference "Attention Is All You Need":
- Figure 1: the entire Transformer architecture
- Section 3.1: N = 6 Encoder layers and N = 6 Decoder layers
- Section 3.4: final Linear layer (d_model -> vocab_size) and Weight Sharing
"""

import torch.nn as nn
from embeddings import TokenEmbedding, PositionalEncoding
from attention import create_padding_mask, create_causal_mask
from layers import EncoderLayer, DecoderLayer


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len=5000, dropout=0.1):
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, src_tokens, src_mask=None):
        x = self.token_embedding(src_tokens)
        x = self.pos_encoding(x)

        for layer in self.layers:
            x = layer(x, src_mask)

        return x


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len=5000, dropout=0.1):
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, tgt_tokens, enc_output, src_mask=None, tgt_mask=None):
        x = self.token_embedding(tgt_tokens)
        x = self.pos_encoding(x)

        for layer in self.layers:
            x = layer(x, enc_output, src_mask, tgt_mask)

        return x


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=512,
        num_layers=6,
        num_heads=8,
        d_ff=2048,
        max_len=5000,
        dropout=0.1,
        pad_id=0,
        share_weights=False,
    ):
        super().__init__()
        self.pad_id = pad_id

        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            max_len=max_len,
            dropout=dropout,
        )
        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            max_len=max_len,
            dropout=dropout,
        )

        # Final Linear layer on top of the Decoder (Figure 1): d_model -> tgt_vocab_size
        # Note: we return logits (before Softmax) because PyTorch's nn.CrossEntropyLoss
        # already includes LogSoftmax internally, which is more accurate and stable!
        self.output_linear = nn.Linear(d_model, tgt_vocab_size, bias=False)

        # Weight Sharing (Section 3.4): share the weight matrix between the 2 embedding layers
        # and the pre-softmax Linear layer (when source and target share a vocabulary).
        if share_weights:
            assert src_vocab_size == tgt_vocab_size, "share_weights requires a shared vocab_size"
            self.decoder.token_embedding.embedding.weight = self.encoder.token_embedding.embedding.weight
            self.output_linear.weight = self.decoder.token_embedding.embedding.weight

    def make_masks(self, src_tokens, tgt_tokens):
        # 1. Padding mask for the source sentence: shape (batch, 1, src_len)
        src_mask = create_padding_mask(src_tokens, self.pad_id)

        # 2. Padding mask for the target sentence: shape (batch, 1, tgt_len)
        tgt_pad_mask = create_padding_mask(tgt_tokens, self.pad_id)

        # 3. Causal mask for the target sentence: shape (1, tgt_len, tgt_len)
        tgt_len = tgt_tokens.size(1)
        tgt_causal_mask = create_causal_mask(tgt_len, device=tgt_tokens.device)

        # Combine Padding Mask & Causal Mask with AND (&) -> shape (batch, tgt_len, tgt_len)
        tgt_mask = tgt_pad_mask & tgt_causal_mask
        return src_mask, tgt_mask

    def forward(self, src_tokens, tgt_tokens):
        src_mask, tgt_mask = self.make_masks(src_tokens, tgt_tokens)

        # Step 1: the Encoder reads and understands the source sentence
        enc_output = self.encoder(src_tokens, src_mask)

        # Step 2: the Decoder generates the target sentence based on enc_output
        dec_output = self.decoder(tgt_tokens, enc_output, src_mask, tgt_mask)

        # Step 3: the final Linear layer scores every word in the vocabulary
        # logits shape: (batch_size, tgt_seq_len, tgt_vocab_size)
        logits = self.output_linear(dec_output)
        return logits
