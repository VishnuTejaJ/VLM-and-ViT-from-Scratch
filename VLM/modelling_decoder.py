import torch
from torch import nn
import torch.nn.functional as F
from config import (
    EMBED_DIM,
    MAX_SEQ_LEN,
    VOCAB_SIZE,
    DECODER_LAYERS,
    DECODER_HEADS,
    MLP_HIDDEN_DIM,
)


class CausalSelfAttention(nn.Module):
    """
    Masked multi-head self-attention over caption tokens: token i can only
    attend to tokens <= i, so the decoder can be trained with teacher forcing
    and used autoregressively at inference without seeing the future.
    """

    def __init__(self, embed_dim, num_heads, max_seq_len, dropout=0.0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.W_query = nn.Linear(embed_dim, embed_dim)
        self.W_key = nn.Linear(embed_dim, embed_dim)
        self.W_value = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        causal_mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x):
        b, t, d = x.shape

        q = self.W_query(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_key(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_value(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = q @ k.transpose(2, 3) / self.head_dim ** 0.5
        attn_scores = attn_scores.masked_fill(self.causal_mask[:t, :t], float("-inf"))
        attn_weights = self.dropout(torch.softmax(attn_scores, dim=-1))

        context = (attn_weights @ v).transpose(1, 2).contiguous().view(b, t, d)
        return self.out_proj(context)


class CrossAttention(nn.Module):
    """
    Multi-head cross-attention: caption tokens (queries) attend over the
    image encoder's patch tokens (keys/values), letting the decoder condition
    its generation on visual content.
    """

    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.W_query = nn.Linear(embed_dim, embed_dim)
        self.W_key = nn.Linear(embed_dim, embed_dim)
        self.W_value = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory):
        """
        Args:
            x: caption token hidden states, (batch, t, embed_dim)
            memory: image patch tokens, (batch, num_patches, embed_dim)
        """
        b, t, d = x.shape
        _, m, _ = memory.shape

        q = self.W_query(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_key(memory).view(b, m, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_value(memory).view(b, m, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = q @ k.transpose(2, 3) / self.head_dim ** 0.5
        attn_weights = self.dropout(torch.softmax(attn_scores, dim=-1))

        context = (attn_weights @ v).transpose(1, 2).contiguous().view(b, t, d)
        return self.out_proj(context)


class DecoderBlock(nn.Module):
    """
    One decoder layer: causal self-attention -> cross-attention to image
    tokens -> feed-forward, each with a residual connection + pre-LayerNorm.
    """

    def __init__(self, embed_dim, num_heads, mlp_hidden_dim, max_seq_len, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.self_attn = CausalSelfAttention(embed_dim, num_heads, max_seq_len, dropout)

        self.ln2 = nn.LayerNorm(embed_dim)
        self.cross_attn = CrossAttention(embed_dim, num_heads, dropout)

        self.ln3 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, embed_dim),
        )

    def forward(self, x, memory):
        x = x + self.self_attn(self.ln1(x))
        x = x + self.cross_attn(self.ln2(x), memory)
        x = x + self.mlp(self.ln3(x))
        return x


class LanguageDecoder(nn.Module):
    """
    Transformer language decoder for image-conditioned caption generation.

    Given previous caption tokens and the image encoder's patch tokens, this
    predicts a distribution over the next token at every position (teacher
    forcing during training; autoregressive greedy/sampling decoding at
    inference).
    """

    def __init__(
        self,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        embed_dim=EMBED_DIM,
        num_heads=DECODER_HEADS,
        num_layers=DECODER_LAYERS,
        mlp_hidden_dim=MLP_HIDDEN_DIM,
        dropout=0.0,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Parameter(torch.randn(1, max_seq_len, embed_dim))

        self.blocks = nn.ModuleList(
            [
                DecoderBlock(embed_dim, num_heads, mlp_hidden_dim, max_seq_len, dropout)
                for _ in range(num_layers)
            ]
        )
        self.ln_final = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, token_ids, image_tokens):
        """
        Args:
            token_ids: caption tokens fed as decoder input, (batch, t)
                       (typically the caption shifted right, i.e. <SOS>..word_{n-1})
            image_tokens: image encoder patch tokens (incl. CLS), (batch, num_patches + 1, embed_dim)
        Returns:
            logits over the vocabulary at each position, (batch, t, vocab_size)
        """
        t = token_ids.size(1)
        x = self.token_embedding(token_ids) + self.position_embedding[:, :t, :]

        for block in self.blocks:
            x = block(x, image_tokens)

        x = self.ln_final(x)
        return self.head(x)

    @torch.no_grad()
    def generate(self, image_tokens, sos_idx, eos_idx, max_new_tokens=None):
        """
        Greedy autoregressive decoding for a single image (batch size 1).
        Returns a list of generated token ids (excluding <SOS>, including <EOS> if produced).
        """
        max_new_tokens = max_new_tokens or (self.max_seq_len - 1)
        device = image_tokens.device
        tokens = torch.tensor([[sos_idx]], device=device)
        generated = []

        for _ in range(max_new_tokens):
            logits = self.forward(tokens, image_tokens)
            next_token = logits[0, -1].argmax(dim=-1).item()
            generated.append(next_token)
            if next_token == eos_idx:
                break
            tokens = torch.cat(
                [tokens, torch.tensor([[next_token]], device=device)], dim=1
            )
            if tokens.size(1) >= self.max_seq_len:
                break

        return generated
