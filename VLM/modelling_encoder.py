import torch
import torch.nn as nn
import torch.nn.functional as F
from config import (
    NUM_CHANNELS,
    EMBED_DIM,
    PATCH_SIZE,
    NUM_PATCHES,
    NUM_HEADS,
    MLP_HIDDEN_DIM,
    NUM_LAYERS,
    MAX_SEQ_LEN,
    VOCAB_SIZE,
)


class PatchEmbedding(nn.Module):
    """
    Converts images into patch embeddings using convolution.
    """

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(
            in_channels=NUM_CHANNELS,
            out_channels=EMBED_DIM,
            kernel_size=PATCH_SIZE,
            stride=PATCH_SIZE,
        )

    def forward(self, x):
        """
        Args:
            x: Input images of shape (batch_size, channels, height, width)
        Returns:
            Patch embeddings of shape (batch_size, num_patches, embed_dim)
        """
        x = self.patch_embed(x)  # (B, embed_dim, H', W')
        x = x.flatten(2)  # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention mechanism for the transformer encoder.
    """

    def __init__(self, d_in, d_out, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, num_tokens, d_in)
        Returns:
            Context vectors of shape (batch_size, num_tokens, d_out)
        """
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Reshape for multi-head attention
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose to (batch, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute attention scores
        attn_scores = queries @ keys.transpose(2, 3)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec


class TransformerEncoder(nn.Module):
    """
    Single transformer encoder block with self-attention and feed-forward network.
    """

    def __init__(self):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(EMBED_DIM)
        self.multihead_attn = MultiHeadAttention(
            d_in=EMBED_DIM,
            d_out=EMBED_DIM,
            dropout=0.0,
            num_heads=NUM_HEADS,
            qkv_bias=False,
        )
        self.layernorm2 = nn.LayerNorm(EMBED_DIM)
        self.mlp = nn.Sequential(
            nn.Linear(in_features=EMBED_DIM, out_features=MLP_HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(in_features=MLP_HIDDEN_DIM, out_features=EMBED_DIM),
        )

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, num_tokens, embed_dim)
        Returns:
            Output tensor of shape (batch_size, num_tokens, embed_dim)
        """
        # Self-attention with residual connection
        residual1 = x
        x = self.layernorm1(x)
        x = self.multihead_attn(x)
        x = x + residual1

        # Feed-forward network with residual connection
        residual2 = x
        x = self.layernorm2(x)
        x = self.mlp(x)
        x = x + residual2

        return x


class ImageEncoder(nn.Module):
    """
    Vision Transformer image encoder.

    Returns both the full patch-token sequence (used as cross-attention memory
    by the language decoder) and a pooled, projected, L2-normalized embedding
    (used for contrastive alignment with the text encoder).
    """

    def __init__(self, proj_dim=EMBED_DIM):
        super().__init__()
        self.patch_embedding = PatchEmbedding()

        # Learnable CLS token and positional embeddings
        self.cls_token = nn.Parameter(torch.randn(1, 1, EMBED_DIM))
        self.position_embedding = nn.Parameter(
            torch.randn(1, NUM_PATCHES + 1, EMBED_DIM)
        )

        # Stack of transformer encoder blocks
        self.transformer_blocks = nn.Sequential(
            *[TransformerEncoder() for _ in range(NUM_LAYERS)]
        )

        # Projection head into the shared contrastive embedding space
        self.proj = nn.Linear(EMBED_DIM, proj_dim)

    def forward(self, x):
        """
        Args:
            x: Input images of shape (batch_size, channels, height, width)
        Returns:
            tokens: patch token sequence, shape (batch_size, num_patches + 1, embed_dim)
                    (index 0 is the CLS token) — used as decoder cross-attn memory
            pooled: L2-normalized projected CLS embedding, shape (batch_size, proj_dim)
                    — used for contrastive alignment
        """
        x = self.patch_embedding(x)
        B = x.size(0)

        # Prepend CLS token
        cls_token = self.cls_token.expand(B, 1, -1)
        x = torch.cat([cls_token, x], dim=1)

        # Add positional embeddings
        x = x + self.position_embedding

        # Pass through transformer encoders
        tokens = self.transformer_blocks(x)

        pooled = self.proj(tokens[:, 0])
        pooled = F.normalize(pooled, dim=-1)

        return tokens, pooled


class TextEncoder(nn.Module):
    """
    Transformer text encoder used to produce a pooled, projected,
    L2-normalized caption embedding for contrastive alignment with images.
    """

    def __init__(self, vocab_size=VOCAB_SIZE, max_seq_len=MAX_SEQ_LEN, proj_dim=EMBED_DIM):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.text_embedding = nn.Embedding(vocab_size, EMBED_DIM)
        self.position_embedding = nn.Parameter(torch.randn(1, max_seq_len, EMBED_DIM))
        self.transformer_blocks = nn.Sequential(
            *[TransformerEncoder() for _ in range(NUM_LAYERS)]
        )
        self.proj = nn.Linear(EMBED_DIM, proj_dim)

    def forward(self, token_ids, pad_idx=0):
        """
        Args:
            token_ids: Input text tokens of shape (batch_size, seq_len), seq_len <= max_seq_len
            pad_idx: vocabulary index of the <PAD> token (0, per Vocabulary's fixed mapping)
        Returns:
            L2-normalized projected embedding, shape (batch_size, proj_dim)
        """
        seq_len = token_ids.size(1)
        mask = (token_ids != pad_idx).float().unsqueeze(-1)  # (B, T, 1)

        x = self.text_embedding(token_ids)
        x = x + self.position_embedding[:, :seq_len, :]
        x = self.transformer_blocks(x)

        # Masked mean pool: average only over real tokens, so <PAD> positions
        # (which vary per-example after collate padding) don't dilute the embedding.
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled = self.proj(pooled)
        pooled = F.normalize(pooled, dim=-1)

        return pooled
