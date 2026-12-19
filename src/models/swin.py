"""Swin Transformer encoder (Liu et al., 2021), implemented from scratch for 2D.

Components: patch embedding -> 4 stages of Swin blocks (window MSA and
shifted-window MSA alternating, relative position bias, pre-LayerNorm, MLP,
stochastic depth) with patch merging between stages. Returns the multi-scale
feature maps of every stage for the U-Net style decoder.

Attention is computed with torch.nn.functional.scaled_dot_product_attention,
passing relative position bias (+ shift mask) as an additive float mask, which
lets PyTorch dispatch to its memory-efficient kernel where supported.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device) >= self.p
        return x * keep / (1 - self.p)


def window_partition(x, w):
    """(B, H, W, C) -> (B, nW, w*w, C)"""
    B, H, W, C = x.shape
    x = x.view(B, H // w, w, W // w, w, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, (H // w) * (W // w), w * w, C)


def window_reverse(win, w, H, W):
    """(B, nW, w*w, C) -> (B, H, W, C)"""
    B, _, _, C = win.shape
    x = win.view(B, H // w, W // w, w, w, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H, W, C)


class WindowAttention(nn.Module):
    def __init__(self, dim, heads, window):
        super().__init__()
        self.heads, self.window = heads, window
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        coords = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (window - 1)
        self.register_buffer("rel_index", rel[..., 0] * (2 * window - 1) + rel[..., 1], persistent=False)

    def forward(self, x, mask=None):
        """x: (B, nW, N, C); mask: (nW, N, N) additive or None."""
        B, nW, N, C = x.shape
        qkv = self.qkv(x).view(B, nW, N, 3, self.heads, C // self.heads).permute(3, 0, 1, 4, 2, 5)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, nW, h, N, d)
        bias = self.rel_bias[self.rel_index.view(-1)].view(N, N, self.heads).permute(2, 0, 1)  # (h,N,N)
        attn_mask = bias.unsqueeze(0)  # (1,h,N,N)
        if mask is not None:
            attn_mask = attn_mask + mask.unsqueeze(1)  # (nW,h,N,N)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask.to(q.dtype))
        out = out.transpose(2, 3).reshape(B, nW, N, C)
        return self.proj(out)


class SwinBlock(nn.Module):
    def __init__(self, dim, heads, window, shift, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        self.window, self.shift = window, shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads, window)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self._mask_cache = {}

    def _shift_mask(self, H, W, device):
        key = (H, W, str(device))
        if key not in self._mask_cache:
            w, s = self.window, self.shift
            img = torch.zeros(1, H, W, 1, device=device)
            cnt = 0
            for hs in (slice(0, -w), slice(-w, -s), slice(-s, None)):
                for ws in (slice(0, -w), slice(-w, -s), slice(-s, None)):
                    img[:, hs, ws, :] = cnt
                    cnt += 1
            win = window_partition(img, w).squeeze(-1)[0]  # (nW, N)
            m = win[:, None, :] - win[:, :, None]
            self._mask_cache[key] = m.masked_fill(m != 0, -1e4).masked_fill(m == 0, 0.0)
        return self._mask_cache[key]

    def forward(self, x):
        """x: (B, H, W, C)"""
        B, H, W, C = x.shape
        h = self.norm1(x)
        mask = None
        if self.shift:
            h = torch.roll(h, shifts=(-self.shift, -self.shift), dims=(1, 2))
            mask = self._shift_mask(H, W, x.device)
        win = window_partition(h, self.window)
        win = self.attn(win, mask)
        h = window_reverse(win, self.window, H, W)
        if self.shift:
            h = torch.roll(h, shifts=(self.shift, self.shift), dims=(1, 2))
        x = x + self.drop_path(h)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchMerging(nn.Module):
    """2x2 neighbourhood concat (4C) -> LayerNorm -> Linear to 2C; halves resolution."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduce = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        x0, x1 = x[:, 0::2, 0::2], x[:, 1::2, 0::2]
        x2, x3 = x[:, 0::2, 1::2], x[:, 1::2, 1::2]
        return self.reduce(self.norm(torch.cat([x0, x1, x2, x3], dim=-1)))


class PatchEmbed(nn.Module):
    def __init__(self, cin, dim, patch):
        super().__init__()
        self.proj = nn.Conv2d(cin, dim, patch, stride=patch)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(self.proj(x).permute(0, 2, 3, 1))  # (B,H,W,C)


class SwinEncoder(nn.Module):
    def __init__(self, in_channels=12, embed_dim=48, depths=(2, 2, 2, 2), heads=(3, 6, 12, 24),
                 window=6, patch=4, img_size=192, drop_path=0.1, checkpoint=False):
        super().__init__()
        self.patch_embed = PatchEmbed(in_channels, embed_dim, patch)
        self.checkpoint = checkpoint
        dpr = torch.linspace(0, drop_path, sum(depths)).tolist()
        self.stages, self.merges, self.norms = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        res, dim, k = img_size // patch, embed_dim, 0
        self.dims, self.resolutions = [], []
        for i, d in enumerate(depths):
            if res % window:
                raise ValueError(f"Stage {i} resolution {res} not divisible by window {window}")
            shift = window // 2 if res > window else 0  # no shift when one window covers the map
            blocks = nn.ModuleList(
                SwinBlock(dim, heads[i], window, shift if j % 2 else 0, drop_path=dpr[k + j]) for j in range(d))
            k += d
            self.stages.append(blocks)
            self.norms.append(nn.LayerNorm(dim))
            self.dims.append(dim)
            self.resolutions.append(res)
            if i < len(depths) - 1:
                self.merges.append(PatchMerging(dim))
                dim, res = dim * 2, res // 2
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        """Returns list of feature maps (B, C_i, H_i, W_i) for each stage."""
        x = self.patch_embed(x)
        feats = []
        for i, blocks in enumerate(self.stages):
            for blk in blocks:
                if self.checkpoint and self.training:
                    x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
                else:
                    x = blk(x)
            feats.append(self.norms[i](x).permute(0, 3, 1, 2).contiguous())
            if i < len(self.merges):
                x = self.merges[i](x)
        return feats
