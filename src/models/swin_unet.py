"""Hybrid Swin-Transformer encoder + U-Net style CNN decoder (2.5D), with optional
Text-Spatial Attention on the two deepest encoder scales.

Input 12x192x192 (3 adjacent slices x 4 modalities)

  conv stem   : ConvBlock(12->24)        @192   (skip s0)
                ConvBlock stride-2 (->32)@96    (skip s1)
  Swin        : patch4 embed 48          @48 ┐
                stage1 C=48  @48 (skip f1)   │ window 6, shifted windows
                stage2 C=96  @24 (skip f2)   │ heads 3/6/12/24
                stage3 C=192 @12 (skip f3)   │ depths 2/2/2/2
                stage4 C=384 @6  (bottleneck)┘
  [TSA]       : cross-attention text->space on f3 and bottleneck (optional)
  decoder     : Up(384->192,+f3)@12, Up(192->96,+f2)@24, Up(96->48,+f1)@48,
                Up(48->32,+s1)@96,  Up(32->24,+s0)@192, 1x1 head -> 3 (WT,TC,ET)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..attention.text_spatial import TextSpatialAttention, TextTokens, LearnedTokens
from .blocks import ConvBlock, UpBlock
from .swin import SwinEncoder


class SwinUNet(nn.Module):
    def __init__(self, in_channels=12, out_channels=3, img_size=192, embed_dim=48, depths=(2, 2, 2, 2),
                 heads=(3, 6, 12, 24), window=6, drop_path=0.1, checkpoint=False,
                 tsa=None, text_embeddings=None, text_mask=None, n_learned_tokens=None):
        """tsa: None | 'text' | 'learned'."""
        super().__init__()
        self.stem0 = ConvBlock(in_channels, 24)
        self.stem1 = nn.Sequential(nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False),
                                   nn.InstanceNorm2d(32, affine=True), nn.LeakyReLU(0.01, inplace=True),
                                   ConvBlock(32, 32))
        self.encoder = SwinEncoder(in_channels, embed_dim, depths, heads, window, 4, img_size, drop_path, checkpoint)
        d = self.encoder.dims  # [48, 96, 192, 384]
        self.tsa_mode = tsa
        if tsa is not None:
            if tsa == "text":
                if text_embeddings is None:
                    raise ValueError("tsa='text' requires text_embeddings")
                if text_mask is None:
                    text_mask = torch.ones(text_embeddings.shape[0], dtype=torch.bool)
                self.tokens = TextTokens(text_embeddings, text_mask)
                tdim = text_embeddings.shape[-1]
            elif tsa == "learned":
                self.tokens = LearnedTokens(n_learned_tokens, 768)
                tdim = 768
            else:
                raise ValueError(tsa)
            self.tsa3 = TextSpatialAttention(d[2], tdim, heads=8)
            self.tsa4 = TextSpatialAttention(d[3], tdim, heads=8)
        self.up4 = UpBlock(d[3], d[2], d[2])
        self.up3 = UpBlock(d[2], d[1], d[1])
        self.up2 = UpBlock(d[1], d[0], d[0])
        self.up1 = UpBlock(d[0], 32, 32)
        self.up0 = UpBlock(32, 24, 24)
        self.head = nn.Conv2d(24, out_channels, 1)

    def forward(self, x, text_override=None, return_attn=False):
        """text_override: optional (emb, mask) to replace the stored tokens (used for
        ablation/sensitivity tests, e.g. zeroed or shuffled text)."""
        s0 = self.stem0(x)
        s1 = self.stem1(s0)
        f1, f2, f3, f4 = self.encoder(x)
        if self.tsa_mode is not None:
            emb, mask = text_override if text_override is not None else self.tokens()
            f3 = self.tsa3(f3, emb, mask, return_attn)
            f4 = self.tsa4(f4, emb, mask, return_attn)
        y = self.up4(f4, f3)
        y = self.up3(y, f2)
        y = self.up2(y, f1)
        y = self.up1(y, s1)
        y = self.up0(y, s0)
        return self.head(y)
