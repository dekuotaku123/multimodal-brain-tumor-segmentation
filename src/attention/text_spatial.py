"""Text-Spatial Attention (TSA).

Spatial tokens from an encoder feature map (B, C, H, W) attend to a set of text
tokens (T, D_text) via multi-head cross-attention:

    X  = flatten(F) in R^{B x HW x C}
    T' = LN(W_t T)             (text projected to C dims)
    A  = softmax( (LN(X) W_q)(T' W_k)^T / sqrt(d) ) (T' W_v)
    X1 = X  + tanh(a1) * W_o A                     (gated residual)
    X2 = X1 + tanh(a2) * MLP(LN(X1))
    F' = reshape(X2) -> decoder

The gates a1, a2 are initialised at a small non-zero value so that the module
starts close to identity (keeping the pretrained/visual pathway intact) while
still receiving gradient at step 0. The attention map (B, heads, HW, T)
is returned for inspection.

Text source in this project: a fixed set of tokens produced by a frozen
biomedical BERT from non-patient-specific descriptions of the three BraTS
regions (see src/attention/text_prompts.py). This is a *controlled
experimental input*, not paired per-patient report supervision.

`LearnedTokens` provides the matched control (E5): identical module, but the
key/value tokens are free learnable parameters with no text-derived content.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextSpatialAttention(nn.Module):
    def __init__(self, dim, text_dim=768, heads=8, mlp_ratio=2.0, gate_init=0.1):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.text_proj = nn.Sequential(nn.Linear(text_dim, dim), nn.LayerNorm(dim))
        self.norm_q = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.o = nn.Linear(dim, dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))
        self.gate_attn = nn.Parameter(torch.tensor(gate_init))
        self.gate_ff = nn.Parameter(torch.tensor(gate_init))
        self.last_attn = None

    def forward(self, feat, text, text_mask=None, return_attn=False):
        """feat (B,C,H,W); text (T,Dt) or (B,T,Dt); text_mask (T,) or (B,T) bool, True=valid."""
        B, C, H, W = feat.shape
        x = feat.flatten(2).transpose(1, 2)  # (B, HW, C)
        if text.dim() == 2:
            text = text.unsqueeze(0).expand(B, -1, -1)
        t = self.text_proj(text.to(x.dtype))
        d = C // self.heads
        q = self.q(self.norm_q(x)).view(B, -1, self.heads, d).transpose(1, 2)
        k, v = self.kv(t).view(B, t.shape[1], 2, self.heads, d).permute(2, 0, 3, 1, 4)
        bias = None
        if text_mask is not None:
            m = text_mask if text_mask.dim() == 2 else text_mask.unsqueeze(0).expand(B, -1)
            bias = torch.zeros(m.shape, dtype=q.dtype, device=q.device).masked_fill(~m, float("-inf"))
            bias = bias[:, None, None, :]
        if return_attn:
            logits = (q @ k.transpose(-1, -2)) / d ** 0.5
            if bias is not None:
                logits = logits + bias
            attn = logits.softmax(-1)
            a = attn @ v
            self.last_attn = attn.detach()
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        a = a.transpose(1, 2).reshape(B, -1, C)
        x = x + torch.tanh(self.gate_attn) * self.o(a)
        x = x + torch.tanh(self.gate_ff) * self.ff(self.norm_ff(x))
        return x.transpose(1, 2).reshape(B, C, H, W)


class TextTokens(nn.Module):
    """Holds frozen precomputed text token embeddings (buffer, not trained)."""

    def __init__(self, embeddings: torch.Tensor, mask: torch.Tensor):
        super().__init__()
        self.register_buffer("emb", embeddings.float())
        self.register_buffer("mask", mask.bool())

    def forward(self):
        return self.emb, self.mask


class LearnedTokens(nn.Module):
    """Control condition: same number/dim of tokens, learnable, no text content."""

    def __init__(self, n_tokens, dim=768):
        super().__init__()
        self.emb = nn.Parameter(torch.randn(n_tokens, dim) * 0.02)
        self.register_buffer("mask", torch.ones(n_tokens, dtype=torch.bool))

    def forward(self):
        return self.emb, self.mask
