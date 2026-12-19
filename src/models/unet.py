"""Conventional 2.5D U-Net baseline (E1)."""
import torch.nn as nn

from .blocks import ConvBlock, UpBlock


class UNet2D(nn.Module):
    def __init__(self, in_channels=12, out_channels=3, base=32, levels=5):
        super().__init__()
        chs = [base * 2 ** i for i in range(levels)]  # 32,64,128,256,512
        self.enc = nn.ModuleList()
        cin = in_channels
        for c in chs:
            self.enc.append(ConvBlock(cin, c))
            cin = c
        self.pool = nn.MaxPool2d(2)
        self.dec = nn.ModuleList(UpBlock(chs[i + 1], chs[i], chs[i]) for i in reversed(range(levels - 1)))
        self.head = nn.Conv2d(chs[0], out_channels, 1)

    def forward(self, x, text=None):
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x)
            if i < len(self.enc) - 1:
                skips.append(x)
                x = self.pool(x)
        for dec, s in zip(self.dec, reversed(skips)):
            x = dec(x, s)
        return self.head(x)
