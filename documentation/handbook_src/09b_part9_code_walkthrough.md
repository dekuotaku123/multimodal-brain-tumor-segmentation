## File 6: `src/models/swin.py` — the Swin Transformer encoder, from scratch

### Responsibility

[[IMPLEMENTED]] This file is the "eyes" of the Swin-UNet models (E2–E5). It takes the 12-channel input slice stack (B, 12, 192, 192) and returns four feature maps at decreasing resolution and increasing depth:

| Stage | Output name | Shape (per image) | Meaning |
|---|---|---|---|
| 1 | f1 | 48 × 48 × 48 | fine detail, 4×4-pixel patches |
| 2 | f2 | 96 × 24 × 24 | mid-level |
| 3 | f3 | 192 × 12 × 12 | coarse, semantic |
| 4 | f4 | 384 × 6 × 6 | bottleneck, whole-brain context |

No pretrained weights and no library (such as `timm`) are used: every piece is written in this file in about 190 lines. That is why it is worth reading carefully, since interviewers often ask "did you just import Swin?"

### Key functions and classes

| Name | What it does |
|---|---|
| `DropPath` | Stochastic depth: randomly skips a residual branch per sample |
| `window_partition` / `window_reverse` | Cut a feature map into 6×6 windows and glue it back |
| `WindowAttention` | Multi-head self-attention inside each window, with relative position bias |
| `SwinBlock` | LayerNorm → (shifted) window attention → residual → LayerNorm → MLP → residual |
| `PatchMerging` | Halves resolution and doubles channels between stages |
| `PatchEmbed` | 4×4 strided convolution that turns pixels into tokens |
| `SwinEncoder` | Builds the 4 stages and returns the feature list |

### The logic, piece by piece

#### `DropPath`: stochastic depth

```python
class DropPath(nn.Module):
    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = torch.rand((x.shape[0],) + (1,) * (x.ndim - 1),
                          device=x.device) >= self.p
        return x * keep / (1 - self.p)
```

For each image in the batch, a coin is flipped. With probability `p` the whole branch output for that image becomes zero, so the block acts as if it were skipped. Survivors are divided by `(1 - p)` so the *expected* value is unchanged; this is the same trick as ordinary dropout. The shape `(B, 1, 1, 1)` means one decision per sample, broadcast over all pixels and channels. At evaluation time (`not self.training`) it does nothing.

> **Analogy:** A football team that trains with random players sitting out each drill. No single player becomes indispensable, so the team is more robust on match day, when everyone plays.

#### `window_partition` and `window_reverse`: pure reshaping

```python
def window_partition(x, w):
    """(B, H, W, C) -> (B, nW, w*w, C)"""
    B, H, W, C = x.shape
    x = x.view(B, H // w, w, W // w, w, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, (H // w) * (W // w), w * w, C)
```

Take a 48×48 map with window 6. `view` reinterprets the height axis 48 as (8 window rows × 6 pixels) and the width the same way, giving (B, 8, 6, 8, 6, C). `permute(0, 1, 3, 2, 4, 5)` moves the two "which window" axes next to each other: (B, 8, 8, 6, 6, C). The final reshape flattens them into 64 windows of 36 tokens each: (B, 64, 36, C). No numbers are computed, only re-indexed, so this is cheap. `window_reverse` is the exact inverse permutation.

> **Key idea:** Attention cost grows with the square of the number of tokens. Global attention on 48×48 = 2304 tokens would compare 2304² ≈ 5.3 million pairs per head. Inside 64 windows of 36 tokens it is 64 × 36² ≈ 83 thousand pairs, about 64 times fewer.

#### `WindowAttention`: attention with a learned sense of relative position

```python
class WindowAttention(nn.Module):
    def __init__(self, dim, heads, window):
        super().__init__()
        self.heads, self.window = heads, window
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(
            torch.zeros((2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        coords = torch.stack(torch.meshgrid(
            torch.arange(window), torch.arange(window),
            indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0)
        rel = rel + (window - 1)
        self.register_buffer(
            "rel_index", rel[..., 0] * (2 * window - 1) + rel[..., 1],
            persistent=False)
```

(The real file writes some of these lines in a single longer line; the wrapping here is for print.)

Three ideas live in the constructor:

1. **One linear layer for Q, K and V.** `qkv` maps each token's C numbers to 3C numbers, later split into query, key and value. One big matrix multiply is faster than three small ones.
2. **Relative position bias table.** Inside a 6×6 window, two tokens can differ by −5…+5 rows and −5…+5 columns: 11 × 11 = 121 possible offsets, i.e. `(2*window-1)**2`. The table stores one learnable number per offset per head (121 × heads).
3. **The index buffer.** For every pair (i, j) of the 36 tokens, `rel_index` stores which of the 121 table rows applies. Adding `window - 1` shifts offsets from −5…5 to 0…10 so they can be used as indices; `row * 11 + col` turns a 2D offset into one number. It is a *buffer* (moves with `.to(device)`, not trained) and `persistent=False` means it is not stored in checkpoints, because it is recomputed from `window` anyway.

The forward pass:

```python
    def forward(self, x, mask=None):
        """x: (B, nW, N, C); mask: (nW, N, N) additive or None."""
        B, nW, N, C = x.shape
        qkv = self.qkv(x).view(B, nW, N, 3, self.heads, C // self.heads)
        qkv = qkv.permute(3, 0, 1, 4, 2, 5)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, nW, h, N, d)
        bias = self.rel_bias[self.rel_index.view(-1)]
        bias = bias.view(N, N, self.heads).permute(2, 0, 1)  # (h,N,N)
        attn_mask = bias.unsqueeze(0)  # (1,h,N,N)
        if mask is not None:
            attn_mask = attn_mask + mask.unsqueeze(1)  # (nW,h,N,N)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask.to(q.dtype))
        out = out.transpose(2, 3).reshape(B, nW, N, C)
        return self.proj(out)
```

Shapes for stage 1 (C = 48, 3 heads, head size d = 16, N = 36 tokens, nW = 64): `qkv` output (B, 64, 36, 144) → view (B, 64, 36, 3, 3, 16) → permute so the "q/k/v" axis comes first: (3, B, 64, 3, 36, 16). The bias is looked up as a (36·36) vector of table rows and reshaped into one 36×36 matrix per head.

The important engineering choice: instead of writing `softmax(q @ k.T / sqrt(d) + bias) @ v` by hand, it calls PyTorch's fused `scaled_dot_product_attention` (SDPA) and passes bias plus shift mask as an **additive float mask**. SDPA computes the same formula, but can use a memory-efficient kernel that never materialises the full attention matrix in slow memory. The module docstring states this intent. `.to(q.dtype)` keeps the mask in bf16 when autocast is active, because SDPA requires matching dtypes.

> **Interview tip:** "Relative position bias" means the model learns, per head, how much token i should prefer token j based only on their offset (for example "the pixel just above me"). It is translation-invariant, unlike absolute position embeddings, and it is added to the attention logits before softmax.

#### `SwinBlock`: the shifted-window trick and its mask

```python
    def forward(self, x):
        """x: (B, H, W, C)"""
        B, H, W, C = x.shape
        h = self.norm1(x)
        mask = None
        if self.shift:
            h = torch.roll(h, shifts=(-self.shift, -self.shift),
                           dims=(1, 2))
            mask = self._shift_mask(H, W, x.device)
        win = window_partition(h, self.window)
        win = self.attn(win, mask)
        h = window_reverse(win, self.window, H, W)
        if self.shift:
            h = torch.roll(h, shifts=(self.shift, self.shift),
                           dims=(1, 2))
        x = x + self.drop_path(h)
        return x + self.drop_path(self.mlp(self.norm2(x)))
```

The block has the standard **pre-norm transformer** shape: normalise, attend, add back; normalise, MLP (Linear C→4C, GELU, Linear 4C→C), add back.

The problem windows create: a token on the edge of window A can never see its neighbour just across the border in window B. The solution in Swin is to alternate two kinds of blocks:

- even blocks (`shift = 0`): regular window grid;
- odd blocks (`shift = 3`, half the window): `torch.roll` slides the whole map 3 pixels up and left, so the same window grid now straddles the old borders.

Rolling is cyclic: pixels pushed off the top re-enter at the bottom. A window at the bottom edge would therefore contain pixels that are actually from opposite sides of the image. They must not attend to each other, which is what the shift mask prevents:

```python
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
            self._mask_cache[key] = m.masked_fill(
                m != 0, -1e4).masked_fill(m == 0, 0.0)
        return self._mask_cache[key]
```

Step by step:

1. Paint a dummy image with 9 region labels (0–8): the three horizontal bands (main area, the band that is now "foreign" because of the shift, and the wrapped-around strip) times the same three vertical bands.
2. Cut the painted image into windows. Now each window knows which region each of its 36 tokens came from.
3. For each pair of tokens, subtract region labels. Zero means "same region, allowed"; non-zero means "came from different sides of the roll, forbidden".
4. Forbidden pairs get −10 000 added to their attention logit. After softmax, e^(−10 000) is effectively zero.

**Why −1e4 and not −infinity?** With bf16 autocast, −inf can produce NaN when a whole row is masked or when it is combined with the bias. A large finite negative number is a common, safer choice. [[INFERRED]] (the code does not state the reason).

**Why the cache?** The mask depends only on (H, W, device), so it is computed once per stage per device and reused for every batch. This is a small but real optimisation; recomputing a Python double loop every forward pass would waste time.

> **Analogy:** Imagine 64 study groups in a classroom. Students only talk within their group (window attention). Next period, everyone moves their desks 3 seats diagonally, so new groups form across old borders (shifted windows). Students who end up in a group only because they "wrapped around" the room from the opposite wall are told not to talk to each other (the mask).

#### `PatchMerging` and `PatchEmbed`

```python
class PatchMerging(nn.Module):
    """2x2 neighbourhood concat (4C) -> LayerNorm -> Linear to 2C."""
    def forward(self, x):
        x0, x1 = x[:, 0::2, 0::2], x[:, 1::2, 0::2]
        x2, x3 = x[:, 0::2, 1::2], x[:, 1::2, 1::2]
        return self.reduce(self.norm(torch.cat([x0, x1, x2, x3], dim=-1)))
```

Strided slicing picks the four pixels of every 2×2 block (top-left, bottom-left, top-right, bottom-right). Concatenating them along the channel axis gives a map half as wide and half as tall with 4C channels; a bias-free Linear then reduces 4C to 2C. This is the transformer equivalent of a stride-2 convolution or pooling step in a CNN.

`PatchEmbed` is a `Conv2d(12, 48, kernel=4, stride=4)` followed by LayerNorm. A 4×4 convolution with stride 4 looks at each non-overlapping 4×4 pixel patch exactly once and turns it into a 48-number token: 192/4 = 48, so the result is a 48×48 grid of tokens. It also permutes to channels-last (B, H, W, C), the layout the Swin blocks use because `nn.Linear` and `nn.LayerNorm` act on the last axis.

#### `SwinEncoder`: assembling the stages

```python
        dpr = torch.linspace(0, drop_path, sum(depths)).tolist()
        res, dim, k = img_size // patch, embed_dim, 0
        for i, d in enumerate(depths):
            if res % window:
                raise ValueError(f"Stage {i} resolution {res} "
                                 f"not divisible by window {window}")
            shift = window // 2 if res > window else 0
            blocks = nn.ModuleList(
                SwinBlock(dim, heads[i], window,
                          shift if j % 2 else 0, drop_path=dpr[k + j])
                for j in range(d))
            # ... append blocks, a LayerNorm, record dim/res
            if i < len(depths) - 1:
                self.merges.append(PatchMerging(dim))
                dim, res = dim * 2, res // 2
```

Points worth explaining in an interview:

- **Drop-path schedule.** `linspace(0, 0.1, 8)` gives 8 rates rising from 0 to 0.1, one per block. Early blocks are almost never dropped, the deepest are dropped most. Deep layers are more redundant, so regularising them more is the standard Swin recipe.
- **Fail fast.** Resolutions are 48, 24, 12, 6. Each must divide by the window 6, otherwise windows would not tile the map. The constructor raises a clear `ValueError` instead of letting a reshape fail mysteriously later. This is why the crop is 192: 192/4 = 48 = 6·8 and the halvings stay divisible.
- **No shift at the last stage.** At stage 4 the map is 6×6, exactly one window. Shifting would only wrap the map onto itself and mask parts of it, with no benefit, so `shift = 0` when `res <= window`. The inline comment says "no shift when one window covers the map".
- **Initialisation.** `self.apply(self._init)` sets every Linear weight from a truncated normal with std 0.02 and zero bias, and LayerNorms to weight 1, bias 0. This is the standard initialisation for transformers trained from scratch.

```python
    def forward(self, x):
        x = self.patch_embed(x)
        feats = []
        for i, blocks in enumerate(self.stages):
            for blk in blocks:
                if self.checkpoint and self.training:
                    x = torch.utils.checkpoint.checkpoint(
                        blk, x, use_reentrant=False)
                else:
                    x = blk(x)
            feats.append(self.norms[i](x).permute(0, 3, 1, 2).contiguous())
            if i < len(self.merges):
                x = self.merges[i](x)
        return feats
```

Each stage's output is layer-normalised and permuted back to channels-first (B, C, H, W) so the convolutional decoder can use it. `.contiguous()` lays the permuted memory out properly for the following convolutions.

**Gradient checkpointing** (optional, `model.grad_checkpoint` in the config) trades compute for memory: activations inside a block are not stored during the forward pass and are recomputed during backward. On a 6 GB GPU this is a safety valve. The verified benchmark peak memory of 1.12 GB for Swin-UNet shows it was not needed at batch 16. [[INFERRED]] that it exists as a safety valve.

### How execution reaches it

`scripts/train.py` → `load_config` → `Trainer.__init__` → `build_model(cfg)` in `src/models/__init__.py` → `SwinUNet(...)` → `SwinEncoder(...)`. At run time `SwinUNet.forward` calls `self.encoder(x)`. At inference: `backend/app/service.py` → `Predictor` → `load_checkpoint_model` → `build_model` → the same classes.

### Why written this way, and alternatives

| Choice here | Alternative | Trade-off |
|---|---|---|
| From scratch | `timm` or MONAI `SwinUNETR` | Library is faster to adopt but hides the mechanics; from scratch proves understanding and avoids a heavy dependency |
| 2D windows | 3D Swin (SwinUNETR) | 3D sees full volume context but needs far more memory than a 6 GB laptop GPU offers |
| SDPA with float mask | Manual softmax | Manual is simpler to read, SDPA is faster and lighter |
| Shift mask cache | Recompute each call | Recompute is simpler, wastes time |
| Window 6, crop 192 | Window 7 (paper default) with 224 input | 7 does not divide 48; 6 does |

---

## File 7: `src/models/swin_unet.py` and `src/models/blocks.py` — the hybrid model

### Responsibility

[[IMPLEMENTED]] Combine the Swin encoder with a convolutional U-Net decoder, plus two convolutional "stem" layers that keep full-resolution detail, and optionally plug Text-Spatial Attention (TSA) into the two deepest scales. Output: 3 logit maps (WT, TC, ET) of size 192×192.

![Figure: Swin-UNet model architecture with optional TSA](ARCHITECTURE_DIAGRAMS/d10_model_arch.mmd)

The diagram reads top to bottom. The 12-channel input goes down **two paths at once**. On the left, two convolutional stems produce full-resolution (24×192×192) and half-resolution (32×96×96) features. On the right, the patch embedding and four Swin stages produce the four feature maps f1–f4. The dotted arrows show where TSA modules attach in E4 and E5 only. The decoder then climbs back up: each `up` block doubles the resolution and joins a skip connection (f3, f2, f1, then the stem features s1 and s0). The final 1×1 convolution gives three numbers per pixel, one per tumour region.

### Key classes

| Name | File | Role |
|---|---|---|
| `ConvBlock` | blocks.py | Two 3×3 convs + InstanceNorm + LeakyReLU with residual |
| `UpBlock` | blocks.py | Transposed conv ×2, concat skip, ConvBlock |
| `SwinUNet` | swin_unet.py | Wires stems, encoder, optional TSA, decoder, head |

### The logic

```python
class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.InstanceNorm2d(cout, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.InstanceNorm2d(cout, affine=True),
        )
        self.skip = nn.Identity() if cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.InstanceNorm2d(cout, affine=True))
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))
```

`bias=False` because InstanceNorm immediately subtracts the mean, which would cancel any bias. InstanceNorm (normalising per image, per channel) rather than BatchNorm because batch statistics are noisy at batch size 16 and differ between training (tumour-enriched) and inference (every slice). The residual `+ self.skip(x)` lets gradients flow directly; a 1×1 conv adapts the channel count when it changes.

```python
class UpBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.conv = ConvBlock(cout + cskip, cout)

    def forward(self, x, skip):
        return self.conv(torch.cat([self.up(x), skip], dim=1))
```

A 2×2 transposed convolution with stride 2 learns how to double the resolution. The upsampled map and the skip feature at the same resolution are stacked along channels and refined.

The forward pass of the whole model:

```python
    def forward(self, x, text_override=None, return_attn=False):
        s0 = self.stem0(x)            # (B, 24, 192, 192)
        s1 = self.stem1(s0)           # (B, 32,  96,  96)
        f1, f2, f3, f4 = self.encoder(x)
        if self.tsa_mode is not None:
            emb, mask = (text_override if text_override is not None
                         else self.tokens())
            f3 = self.tsa3(f3, emb, mask, return_attn)
            f4 = self.tsa4(f4, emb, mask, return_attn)
        y = self.up4(f4, f3)          # (B, 192, 12, 12)
        y = self.up3(y, f2)           # (B,  96, 24, 24)
        y = self.up2(y, f1)           # (B,  48, 48, 48)
        y = self.up1(y, s1)           # (B,  32, 96, 96)
        y = self.up0(y, s0)           # (B,  24, 192, 192)
        return self.head(y)           # (B,   3, 192, 192)
```

(Shape comments added here for teaching; the original has none on these lines.)

**Why the stems exist.** The Swin encoder's finest output is at 48×48 (each token covers 4×4 pixels). Tumour borders, especially the thin enhancing rim (ET), are often only 1–3 pixels wide. Without full-resolution features the decoder would have to invent that detail. The two cheap convolutional stems feed real 192×192 and 96×96 detail into the last two decoder steps. [[INFERRED]] from the architecture docstring; the docstring lists them as skips s0 and s1.

**`text_override`.** The normal path uses the stored tokens (`self.tokens()`). `scripts/evaluate.py` passes zeroed, shuffled or random tokens through this argument to test whether the model actually uses the text (File 18). Making this a forward argument instead of mutating buffers keeps the stored model untouched.

**Constructor validation.** `tsa='text'` without embeddings raises `ValueError`; if no mask is given, all tokens are treated as valid. `tsa='learned'` creates `LearnedTokens(n_learned_tokens, 768)` so E5 has exactly the same token count and width as E4: a matched control.

### How execution reaches it

`build_model` in `src/models/__init__.py` reads `cfg["model"]` and calls `SwinUNet(in_ch, 3, img_size=cfg["data"]["crop"], ...)`, where `in_ch = 4 * (2 * context + 1)` = 4 × 3 = 12. For `tsa: text` it loads `artifacts/text/region_text_embeddings.pt` (or, at inference, the embeddings restored from the checkpoint).

### Why written this way, and alternatives

- **Hybrid instead of pure transformer (Swin-Unet with a transformer decoder).** Convolutional decoders are cheap and good at local detail; transformers are good at global context. The parameter count stays small: 7.013 M for Swin-UNet (5.130 M of it the encoder) vs 8.117 M for the plain U-Net.
- **Transposed conv vs bilinear upsampling + conv.** Bilinear avoids possible checkerboard artefacts; transposed conv is learnable and simple. Either would work.
- **TSA only at f3 and f4.** These have 144 and 36 spatial tokens, so cross-attention to 98 text tokens is cheap. At f1 (2304 tokens) it would cost much more. [[INFERRED]]

---

## File 8: `src/attention/text_spatial.py` — Text-Spatial Attention (E4, E5)

### Responsibility

[[IMPLEMENTED]] A cross-attention module in which every spatial position of an encoder feature map asks "which text tokens are relevant to me?" and mixes their information into itself. Also holds two tiny token providers: `TextTokens` (frozen BiomedBERT embeddings, E4) and `LearnedTokens` (free parameters, E5 control).

Recall from Part 8: the deployed model is E3, which has **no** TSA. This file matters for the research question "does adding text help?" and the answer measured in this project was no significant gain (E3 vs E4 +0.015 in E3's favour, significant; E5 vs E4 +0.015, significant; text-sensitivity changes under 0.5% of WT voxels).

![Figure: Text-Spatial Attention data flow](ARCHITECTURE_DIAGRAMS/d11_tsa.mmd)

The diagram shows the feature map being flattened into spatial tokens (the queries) while the text tokens are projected to the same width and become keys and values. The attention output is multiplied by a small learnable gate and added back (a gated residual), then a gated feed-forward step follows, and the result is reshaped into a feature map for the decoder.

### The logic

Constructor:

```python
        self.text_proj = nn.Sequential(nn.Linear(text_dim, dim),
                                       nn.LayerNorm(dim))
        self.norm_q = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.o = nn.Linear(dim, dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim))
        self.gate_attn = nn.Parameter(torch.tensor(gate_init))
        self.gate_ff = nn.Parameter(torch.tensor(gate_init))
```

`text_proj` converts the 768-wide BERT vectors to the feature width C (192 at f3, 384 at f4). The two gates start at 0.1, so `tanh(0.1) ≈ 0.0997`: the module begins almost as an identity mapping but not exactly zero, so gradients reach the attention weights from step one. The docstring states this reasoning explicitly.

Forward pass, with shapes for f3 (B, 192, 12, 12), 8 heads, 98 text tokens:

```python
        B, C, H, W = feat.shape
        x = feat.flatten(2).transpose(1, 2)        # (B, 144, 192)
        if text.dim() == 2:
            text = text.unsqueeze(0).expand(B, -1, -1)  # (B, 98, 768)
        t = self.text_proj(text.to(x.dtype))       # (B, 98, 192)
        d = C // self.heads                        # 24
        q = self.q(self.norm_q(x)).view(B, -1, self.heads, d)
        q = q.transpose(1, 2)                      # (B, 8, 144, 24)
        k, v = self.kv(t).view(B, t.shape[1], 2, self.heads, d) \
                         .permute(2, 0, 3, 1, 4)   # each (B, 8, 98, 24)
```

(Wrapped and shape-annotated for print.)

`expand` makes the same token set visible to every image in the batch *without copying memory*. The text tokens are the same for every patient: they describe the three regions in general, not this patient.

Masking padded tokens:

```python
        if text_mask is not None:
            m = (text_mask if text_mask.dim() == 2
                 else text_mask.unsqueeze(0).expand(B, -1))
            bias = torch.zeros(m.shape, dtype=q.dtype, device=q.device)
            bias = bias.masked_fill(~m, float("-inf"))
            bias = bias[:, None, None, :]          # (B, 1, 1, 98)
```

The three region descriptions have different lengths, so they are padded; the mask says which of the 98 positions are real. Padding gets −inf so softmax gives it exactly zero weight. Here −inf is safe because every query row always has some valid tokens.

Two computation paths:

```python
        if return_attn:
            logits = (q @ k.transpose(-1, -2)) / d ** 0.5
            if bias is not None:
                logits = logits + bias
            attn = logits.softmax(-1)
            a = attn @ v
            self.last_attn = attn.detach()
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
```

The fused SDPA kernel does not return the attention probabilities. When someone wants to inspect which text tokens each pixel attended to, `return_attn=True` takes an explicit, slower path that keeps them in `last_attn` (detached so no gradient graph is retained). Same formula, two implementations: fast for training, inspectable for analysis.

Gated residuals and reshape back:

```python
        a = a.transpose(1, 2).reshape(B, -1, C)
        x = x + torch.tanh(self.gate_attn) * self.o(a)
        x = x + torch.tanh(self.gate_ff) * self.ff(self.norm_ff(x))
        return x.transpose(1, 2).reshape(B, C, H, W)
```

`tanh` bounds the gate's effect to (−1, 1). The trainer logs `tanh` of all four gates every epoch (`tsa_gates` in `train_log.jsonl`), so you can see whether the network chose to open or close the text pathway.

Token providers:

```python
class TextTokens(nn.Module):
    def __init__(self, embeddings, mask):
        super().__init__()
        self.register_buffer("emb", embeddings.float())
        self.register_buffer("mask", mask.bool())

class LearnedTokens(nn.Module):
    def __init__(self, n_tokens, dim=768):
        super().__init__()
        self.emb = nn.Parameter(torch.randn(n_tokens, dim) * 0.02)
        self.register_buffer("mask", torch.ones(n_tokens, dtype=torch.bool))
```

A **buffer** is saved in the checkpoint and moved to the GPU with the model, but the optimiser never changes it: the BERT text stays frozen. A **Parameter** is trained. This one-word difference is the whole E4 vs E5 experiment: identical module, but in E5 the "tokens" are learned freely with no text meaning. If E5 matches or beats E4 (it did: 0.823 vs 0.807 test mean Dice), then whatever TSA adds is extra capacity, not language understanding.

### How execution reaches it

`SwinUNet.__init__` creates `tsa3` and `tsa4` when `cfg.model.tsa` is `text` or `learned`; `SwinUNet.forward` calls them on f3 and f4. The embeddings file was produced once offline by `scripts/make_text_embeddings.py` from the fixed descriptions in `src/attention/text_prompts.py`.

### Why written this way, and alternatives

| Choice | Alternative | Note |
|---|---|---|
| Cross-attention | FiLM (scale/shift channels from a pooled text vector) | FiLM is cheaper but cannot attend to individual tokens |
| Tokens frozen | Fine-tune BERT | Fine-tuning a 100M-parameter text model for 3 fixed sentences would be pointless and memory-heavy |
| Gate init 0.1 | Gate init 0 (as in Flamingo-style gating) | 0 gives an exact identity but `tanh'(0)·o(a)` still flows; 0.1 is a mild, safe start |
| Learned control | No control | Without E5 you cannot separate "text helps" from "more parameters help" |

---

## File 9: `src/losses/dice_focal.py` — the training objective

### Responsibility

[[IMPLEMENTED]] Turn the model's three logit maps and the three target masks into one number to minimise. Two options: Dice + Focal (E3, E4, E5) and Dice + BCE (E1, E2 via `base.yaml`, which sets `loss.name: dice_bce`).

### The logic

```python
def soft_dice_loss(logits, target, smooth=1.0):
    p = torch.sigmoid(logits.float())
    g = target.float()
    dims = (0, 2, 3)
    inter = (p * g).sum(dims)
    denom = p.sum(dims) + g.sum(dims)
    dice = (2 * inter + smooth) / (denom + smooth)
    return (1 - dice).mean(), dice.detach()
```

- **Sigmoid, not softmax.** The regions overlap (every ET pixel is also TC and WT), so each region is an independent yes/no question. Softmax would force them to compete.
- **`.float()`.** Even under bf16 autocast, the sums over about 590 000 pixels (16 × 192 × 192) are done in float32 for precision.
- **`dims = (0, 2, 3)`** sums over batch, height and width but *not* channels. The result is one Dice per region computed across the whole batch: "batch Dice". Many slices have no ET at all; a per-image Dice for those would be 0/0 or extremely noisy. Pooling across the batch avoids that. The docstring explains this in detail.
- **`smooth = 1`** makes an all-empty batch give Dice ≈ 1 (loss ≈ 0) instead of NaN.
- The second return value (detached Dice per region) is for logging only.

```python
def focal_loss(logits, target, gamma=2.0, alpha=None):
    logits, target = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(logits, target,
                                             reduction="none")
    p_t = torch.exp(-bce)  # = p if g=1 else 1-p, computed stably
    loss = (1 - p_t) ** gamma * bce
    if alpha is not None:
        loss = (alpha * target + (1 - alpha) * (1 - target)) * loss
    return loss.mean()
```

A neat numerical trick: BCE equals −log(p_t), so `exp(-bce)` recovers p_t without computing a sigmoid and a log separately (which could overflow for large logits). With γ = 2, a pixel the model already gets 95% right has weight (0.05)² = 0.0025, so the millions of easy background pixels hardly contribute and the gradient concentrates on hard pixels. `alpha` is supported but not set in any config (`build_loss` passes `l.get("alpha")`, which is None).

```python
def build_loss(cfg):
    l = cfg["loss"]
    if l["name"] == "dice_focal":
        return DiceFocalLoss(l.get("lambda_dice", 1.0),
                             l.get("lambda_focal", 1.0),
                             l.get("gamma", 2.0), l.get("alpha"))
    if l["name"] == "dice_bce":
        return DiceBCELoss(l.get("lambda_dice", 1.0),
                           l.get("lambda_bce", 1.0))
    raise ValueError(l["name"])
```

A small **factory**: the config names the loss and the code picks the class. Unknown names fail loudly. Each loss class returns `(total, parts_dict)`; the trainer averages the parts per epoch and logs them (`dice_loss`, `focal_loss` or `bce_loss`).

### How execution reaches it

`Trainer.__init__` → `build_loss(cfg)`; every batch in `Trainer.train` → `self.loss_fn(logits, y)`; also `Trainer._val_loss`. The loss is never used at inference.

### Why written this way, and alternatives

Dice alone optimises overlap directly but has noisy gradients early in training; BCE/Focal give dense per-pixel gradients. Combining them is the standard BraTS practice. Alternatives: Tversky loss (weights false negatives more), boundary loss, or MONAI's `DiceFocalLoss` (equivalent, but a dependency). E2 and E3 are a clean ablation of exactly this choice: `configs/e2_swin.yaml` and `configs/e3_swin_dicefocal.yaml` have the same model and differ only in `loss.name`. The measured E3−E2 difference was +0.007 mean Dice with a bootstrap interval of [−0.002, +0.016]: not statistically significant, so the honest claim is "Dice+Focal was at least as good", not "Focal clearly helped".

---

## File 10: `src/training/trainer.py`, `gpu_aug.py` and `config.py` — the training engine

### Responsibility

[[IMPLEMENTED]] `trainer.py` owns everything about one training run: building the model, optimiser and scheduler; the epoch loop; validation; early stopping; checkpointing; resuming after a crash; logging. `gpu_aug.py` applies augmentation on the GPU. `config.py` turns YAML files plus command-line overrides into one configuration dictionary.

![Figure: The training loop](ARCHITECTURE_DIAGRAMS/d15_training_loop.mmd)

Read the diagram as a loop within a loop. The outer loop is epochs: each starts by resampling 6000 slices (60% with tumour), and ends with validation on 25 patients, a "best?" decision, an atomic save, and an early-stopping check (8 epochs without improvement, or 40 epochs total). The inner loop is batches: load 16 slices, augment on the GPU, forward pass in bf16, loss, backward, and every second batch an optimiser step with gradient clipping and a learning-rate update.

### Key functions

| Name | Role |
|---|---|
| `load_config`, `deep_merge` | base.yaml + experiment YAML + `-o key=value` overrides |
| `seed_everything`, `_worker_init` | Reproducible randomness |
| `lr_lambda` | Warmup then cosine learning-rate multiplier |
| `validate_cases` | Per-patient 3D Dice on the validation monitor set |
| `Trainer._state` / `_save` / `_maybe_resume` | Checkpoint, atomic write, resume |
| `Trainer.train` | The loop |
| `Trainer._val_loss` | Loss on 512 fixed validation slices |
| `gpu_augment` | Flips and intensity jitter on the GPU |

### Configuration: `config.py`

```python
def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = (deep_merge(out[k], v)
                  if isinstance(v, dict) and isinstance(out.get(k), dict)
                  else v)
    return out

def load_config(path, overrides=None):
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    exp = yaml.safe_load(Path(path).read_text())
    cfg = deep_merge(base, exp)
    for ov in overrides or []:  # "train.epochs=2"
        key, val = ov.split("=", 1)
        d = cfg
        *parents, last = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(val)
    return cfg
```

Three layers, later wins: shared defaults, the experiment file (e.g. `configs/e3_swin_dicefocal.yaml` only lists what differs), and command-line overrides. "Deep" means nested dictionaries are merged key by key: an experiment can change `train.lr` without wiping out `train.epochs`. `yaml.safe_load(val)` on overrides turns the text "2" into the integer 2 and "true" into a boolean. `safe_load` (not `load`) refuses to construct arbitrary Python objects from YAML, which is the secure default.

### Learning-rate schedule

```python
def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return f
```

`LambdaLR` multiplies the base LR (3e-4) by this factor. Steps 0–199 climb linearly to 1; afterwards a half cosine falls from 1 to 0 at `total`. With `samples_per_epoch` 6000, batch 16 and accumulation 2, `steps_per_epoch = ceil(6000 / 32) = 188` and `total = 188 × 40 = 7520` optimiser steps. Because `total` is based on the planned 40 epochs, a run that early-stops (E1 at 15, E4 at 20) never reaches the low-LR tail. That is a real limitation worth stating honestly. `min(prog, 1.0)` guards against going past the end.

### Construction and the validation subset

```python
        self.steps_per_epoch = math.ceil(
            t["samples_per_epoch"] / (t["batch_size"] * t["grad_accum"]))
        self.total_steps = self.steps_per_epoch * t["epochs"]
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lr_lambda(t["warmup_steps"], self.total_steps))
        self.gpu_loader = t.get("loader", "dataloader") == "threads"
        self.train_ds = SliceDataset(
            cache_dir, split["train"], cfg["data"]["context"],
            augment=not self.gpu_loader, raw=self.gpu_loader, ...)
        rng = random.Random(t["seed"])
        val = list(split["val"])
        self.val_ids = sorted(rng.sample(
            val, min(t.get("val_cases", len(val)), len(val))))
```

`gpu_loader` switches between two data paths. With `loader: threads` the dataset returns raw float16 arrays (no CPU augmentation) and augmentation happens on the GPU; otherwise a standard PyTorch `DataLoader` with CPU augmentation is used. The `base.yaml` comment records that E1 and E3 used CPU augmentation while E2, E4 and E5 used the threaded loader with GPU augmentation. Both apply the same transformations (the `gpu_aug.py` docstring says it is "equivalent to SliceDataset._augment").

The validation monitor is 25 of the 73 validation patients, picked once with a seeded private RNG and sorted. Validating all 73 every epoch would cost about three times as long. The final model choice (E3) was confirmed on all 73 afterwards.

### The inner loop

```python
            self.opt.zero_grad(set_to_none=True)
            for i, (x, y) in enumerate(loader):
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                if self.gpu_loader:
                    x, y = gpu_augment(x.float(), y.float())
                with torch.autocast(self.device.type,
                                    dtype=torch.bfloat16, enabled=use_amp):
                    logits = self.model(x)
                loss, parts = self.loss_fn(logits, y)
                (loss / t["grad_accum"]).backward()
                if (i + 1) % t["grad_accum"] == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), t["grad_clip"])
                    self.opt.step()
                    self.sched.step()
                    self.opt.zero_grad(set_to_none=True)
```

Line by line:

- `non_blocking=True` lets the CPU→GPU copy overlap with computation (most effective with pinned memory).
- `autocast(bfloat16)` runs matrix multiplies in bf16, about twice as fast and half the memory. Note the loss is computed **outside** the autocast block, and the loss functions call `.float()` anyway, so the sensitive reductions stay in float32. bf16 has the same exponent range as float32, so no `GradScaler` is needed (unlike float16).
- **Gradient accumulation**: dividing the loss by 2 and stepping every second batch gives the gradient of an effective batch of 32 while only 16 slices are in memory.
- **Clipping** rescales the gradient if its global norm exceeds 1.0, which protects against rare explosive batches, especially in transformers early on.
- `set_to_none=True` frees gradient memory instead of filling it with zeros, slightly faster.

### End of epoch: validate, decide, log, save

```python
            val = validate_cases(self.model, self.cache_dir, self.val_ids,
                                 self.cfg["data"]["context"], self.device)
            val_loss = self._val_loss()
            metric = val["mean_dice"]
            is_best = metric > self.best
            if is_best:
                self.best, self.bad_epochs = metric, 0
            else:
                self.bad_epochs += 1
```

`validate_cases` predicts every slice of each monitor patient with `predict_slices` (the same function used at deployment), thresholds at 0.5, converts the ground truth to regions, and computes per-patient 3D Dice with `case_metrics(..., compute_hd=False)` (HD95 is slow, so it is skipped during training). The comment says these run on the cropped cache; final test metrics are computed in the original 240×240×155 grid by `scripts/evaluate.py`.

The selection metric is **mean Dice over WT/TC/ET**, not validation loss. Loss is logged as a second signal (`_val_loss` on 512 fixed, seed-123 slices) but the decision uses the quantity you actually care about.

The log record written to `train_log.jsonl` contains per-region validation Dice, losses, LR, timing and peak GPU memory, and for TSA models the four `tanh(gate)` values. One JSON object per line ("JSON Lines") means a crash mid-run leaves all earlier lines readable.

### Checkpointing and exact resume

```python
    def _state(self, epoch):
        return {
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict(), "epoch": epoch,
            "best_metric": self.best, "bad_epochs": self.bad_epochs,
            "history": self.history, "config": self.cfg,
            "rng": {"py": random.getstate(), "np": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": (torch.cuda.get_rng_state_all()
                             if torch.cuda.is_available() else None),
                    "ds": self.train_ds.rng.bit_generator.state},
        }

    def _save(self, epoch, is_best):
        st = self._state(epoch)
        tmp = self.out / "last.pt.tmp"
        torch.save(st, tmp)
        tmp.replace(self.out / "last.pt")
        if is_best:
            torch.save({"model": st["model"], "config": self.cfg,
                        "epoch": epoch, "best_metric": self.best},
                       self.out / "best.pt")
```

Two files with two purposes:

- `last.pt` is everything needed to continue *exactly*: weights, optimiser moments (AdamW keeps two running averages per parameter), scheduler position, early-stopping counters, history, and five random-number-generator states (Python, NumPy, PyTorch CPU, CUDA, and the dataset's own generator). Restoring all of them means a resumed run draws the same slices and the same augmentations as an uninterrupted one would have.
- `best.pt` is small (weights + config + epoch + metric) and is what evaluation and deployment use. `artifacts/checkpoints/deploy/model.pt` (26.8 MB, epoch 32 of E3) was derived from E3's best checkpoint.

**Atomic write:** saving to `last.pt.tmp` and then `replace` means that if the process dies mid-save (power cut, the user stopping training), the old `last.pt` is still intact. `Path.replace` is an atomic rename on the same filesystem. This was used in practice: training was stopped and resumed during the project.

`_maybe_resume` is called at the end of `__init__`: if `last.pt` exists in the output folder, everything above is restored and training continues from `epoch + 1`. No flag is needed; rerunning the same command resumes.

### `gpu_aug.py`

```python
def gpu_augment(x, y, n_mod=4):
    B, C = x.shape[:2]
    dev = x.device
    for dim in (-1, -2):
        f = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
        x = torch.where(f, x.flip(dim), x)
        y = torch.where(f, y.flip(dim), y)
    m = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
    reps = C // n_mod
    scale = (1 + (torch.rand(B, n_mod, device=dev) * 0.2 - 0.1)) \
        .repeat(1, reps)[:, :, None, None]
    shift = (torch.rand(B, n_mod, device=dev) * 0.2 - 0.1) \
        .repeat(1, reps)[:, :, None, None]
    xi = torch.where(x != 0, x * scale + shift, torch.zeros_like(x))
    return torch.where(m, xi, x), y
```

Everything is done for the whole batch at once with per-sample random decisions, no Python loop over images:

- Flips: for each of the two in-plane axes, a per-sample coin; `torch.where` picks the flipped or original version. Image and target are flipped together so labels stay aligned.
- Intensity: one scale in [0.9, 1.1] and one shift in [−0.1, 0.1] **per modality**. `repeat(1, reps)` copies those 4 values across the 3 context slices, so the channels of one modality (which are interleaved as [slice0: m0..m3, slice1: m0..m3, ...]) get the same change. [[INFERRED]] that the channel order is slice-major, consistent with `repeat` and with `SliceDataset` stacking slices.
- `x != 0` keeps the background at exactly 0, matching the preprocessing in which outside-brain voxels are zero.

Why on the GPU: augmenting 16 × 12 × 192 × 192 arrays in NumPy competes with data loading for CPU time, while on the GPU these element-wise operations are almost free. [[INFERRED]] (the motivation is not written in the code; the `base.yaml` comment only records which runs used which path).

### How execution reaches it

`python scripts/train.py configs/e3_swin_dicefocal.yaml [-o train.epochs=2]` → `load_config` → `Trainer(cfg, cache_dir, split, out_dir)` → `tr.train()` → returns the best metric; the script then writes `train_summary.json` including total training time.

### Why written this way, and alternatives

| Choice | Alternative | Trade-off |
|---|---|---|
| Hand-written loop | PyTorch Lightning, HF Accelerate | Frameworks give logging and resume for free but hide details; this loop is ~150 lines and fully visible |
| Early stopping on val Dice, patience 8 | Fixed epoch count | Saves time (E1 stopped at 15 epochs); risk of stopping during a plateau |
| JSONL log | TensorBoard, Weights & Biases | No extra service or account; easy to parse for README tables |
| `total_steps` from planned epochs | Recompute after early stop | Not possible in advance; alternative is a plateau-based scheduler |
| Validation every epoch on 25 patients | All 73 | 25 is about 3× cheaper; final selection rechecked on 73 |

---

## File 11: `src/evaluation/metrics.py` — how "how good" is measured

### Responsibility

[[IMPLEMENTED]] Compute, for one patient and one region, Dice, IoU, precision, recall (= sensitivity), specificity, voxel counts, and HD95 (95th-percentile Hausdorff distance in millimetres); then aggregate over patients. The module docstring documents every convention, which matters because results are only comparable if conventions are stated.

### The logic

```python
HD_MAX = float(np.sqrt(240 ** 2 + 240 ** 2 + 155 ** 2))  # 373.13 mm

def confusion(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = int(pred.size) - tp - fp - fn
    return tp, fp, fn, tn
```

`HD_MAX` is the diagonal of the 240×240×155 mm volume: the largest possible distance, used as the penalty when exactly one of prediction and ground truth is empty. Counting true negatives by subtraction avoids a fourth full-volume pass. Casting to Python `int` prevents NumPy integer overflow in later products and keeps the results JSON-serialisable.

```python
def _surface(mask):
    return mask ^ ndimage.binary_erosion(
        mask, structure=ndimage.generate_binary_structure(mask.ndim, 1))

def hd95(pred, gt, spacing=(1.0, 1.0, 1.0)):
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return HD_MAX
    idx = np.argwhere(pred | gt)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = idx.max(0) + 3
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    p, g = pred[sl], gt[sl]
    sp, sg = _surface(p), _surface(g)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dt_g[sp], dt_p[sg]])
    return float(np.percentile(d, 95))
```

How HD95 is computed, in plain words:

1. **Surface** = the mask minus its eroded self (XOR): voxels on the boundary. 6-connectivity (`generate_binary_structure(3, 1)`) means face neighbours only.
2. **Crop** to the bounding box of both masks plus a 2-voxel margin. Distance transforms on a small box instead of 240×240×155 are much faster; the margin keeps boundary voxels from touching the crop edge.
3. **Euclidean distance transform** (EDT) of "not ground-truth surface" gives, for every voxel, the distance in mm to the nearest ground-truth surface voxel. Reading it at predicted surface voxels gives "how far is each predicted boundary point from the true boundary". Doing the same in reverse gives the other direction.
4. Pool both directions (symmetric) and take the 95th percentile. The maximum (plain Hausdorff) would be dominated by one stray voxel; the 95th percentile ignores the worst 5%. The docstring notes this matches `medpy.hd95`.

`sampling=spacing` makes distances physical millimetres. With 1 mm isotropic data, voxels and mm coincide.

```python
def region_metrics(pred, gt, spacing=(1.0, 1.0, 1.0), compute_hd=True):
    tp, fp, fn, tn = confusion(pred, gt)
    gt_empty, pred_empty = tp + fn == 0, tp + fp == 0
    if gt_empty and pred_empty:
        dice = iou = precision = recall = 1.0
    else:
        dice = 2 * tp / (2 * tp + fp + fn)
        iou = tp / (tp + fp + fn)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = (tp / (tp + fn) if tp + fn
                  else (1.0 if pred_empty else 0.0))
    specificity = tn / (tn + fp) if tn + fp else 1.0
    # ... pack into a dict; add hd95 if compute_hd
```

The **empty-mask convention** (BraTS style): some patients have no enhancing tumour. If the model also predicts none, that is perfect (Dice 1, HD95 0). If it predicts a few false voxels, Dice is 0 and HD95 is 373.13 mm. This is why ET mean HD95 values look huge while the median is about 2.4 mm: a handful of empty cases dominate the mean. Explaining this unprompted in an interview shows you understand your own numbers.

```python
def aggregate(per_case, regions=("WT", "TC", "ET")):
    # for each region and metric: mean, std, median over patients
    # ...
        s["micro_dice"] = (2 * tp / (2 * tp + fp + fn)
                           if (2 * tp + fp + fn) else 1.0)
        s["n_cases"] = len(per_case)
        s["n_empty_gt"] = sum(1 for c in per_case
                              if c[r]["gt_voxels"] == 0)
        summary[r] = s
    summary["mean_dice"] = float(np.mean(
        [summary[r]["dice"]["mean"] for r in regions]))
    return summary
```

**Macro** average = compute Dice per patient, then average: every patient counts equally, so small tumours matter. **Micro** Dice = pool all voxels of all patients first: big tumours dominate. Reporting both, plus `n_empty_gt`, makes the numbers auditable. `mean_dice` (average of the three regions' macro Dice) is the single number used for model selection and in the headline table (E3 test: 0.822).

### How execution reaches it

- During training: `Trainer.train` → `validate_cases` → `case_metrics(compute_hd=False)` → `aggregate`.
- Final evaluation: `scripts/evaluate.py` → `case_metrics` with HD95 in the original grid → `aggregate`; per-case results also go to `scripts/paired_stats.py`.
- In the web app: `backend/app/service.py` → `case_metrics` when the user uploaded a ground-truth segmentation, so the report can show Dice and HD95.
- Tests: `tests/test_metrics_report.py` checks known Dice/IoU values, the empty-mask handling, HD95 of a shifted mask, aggregation, and that the metrics are JSON-serialisable.

### Why written this way, and alternatives

MONAI (`DiceMetric`, `HausdorffDistanceMetric`) or `medpy` provide these metrics. Writing them in about 100 lines with SciPy keeps the dependency list short, makes the empty-case convention explicit and testable, and adds the bounding-box crop for speed. The risk of a self-written metric is subtle disagreement with the standard; the docstring states the conventions so others can compare, and the unit tests pin down edge cases. [[PROPOSED]] A cross-check test against `medpy.hd95` on random masks would remove remaining doubt.
