"""
Vision Transformer (ViT) model implementation.
Contains all model components: PatchEmbedding, MultiHeadAttention,
TransformerEncoder, MLPHead, and the main VisionTransformer model.
"""

import torch
import torch.nn as nn
from config import (
    NUM_CHANNELS,
    EMBED_DIM,
    PATCH_SIZE,
    NUM_PATCHES,
    NUM_HEADS,
    MLP_HIDDEN_DIM,
    NUM_LAYERS,
    NUM_CLASSES,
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


class MLPHead(nn.Module):
    """
    Classification head for the Vision Transformer.
    """

    def __init__(self):
        super().__init__()
        self.layernorm = nn.LayerNorm(EMBED_DIM)
        self.mlp = nn.Linear(in_features=EMBED_DIM, out_features=NUM_CLASSES)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, embed_dim)
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        x = self.layernorm(x)
        x = self.mlp(x)
        return x


class VisionTransformer(nn.Module):
    """
    Complete Vision Transformer model.
    Combines patch embedding, positional encoding, transformer encoders, and classification head.
    """

    def __init__(self):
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

        self.mlp_head = MLPHead()

    def forward(self, x):
        """
        Args:
            x: Input images of shape (batch_size, channels, height, width)
        Returns:
            Class logits of shape (batch_size, num_classes)
        """
        # Convert images to patch embeddings
        x = self.patch_embedding(x)
        B = x.size(0)

        # Prepend CLS token
        cls_token = self.cls_token.expand(B, 1, -1)
        x = torch.cat([cls_token, x], dim=1)

        # Add positional embeddings
        x = x + self.position_embedding

        # Pass through transformer encoders
        x = self.transformer_blocks(x)

        # Use CLS token for classification
        x = x[:, 0]
        x = self.mlp_head(x)

        return x
