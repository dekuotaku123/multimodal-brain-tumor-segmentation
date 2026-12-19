# Architecture

All numbers below come from the code: `scripts/benchmark_models.py` produces `artifacts/results/model_benchmark.json`, and a forward-hook dump on the actual modules gives the shapes.

## Input representation (2.5D)

- For a centre axial slice *z*, take slices *z−1, z, z+1* of each of the four modalities (T1, T1ce, T2, FLAIR). That gives **12 input channels**. At volume edges the edge slice is replicated.
- In-plane size is **192×192**, cropped from the 240×240 grid around the brain bounding box. No resampling is needed because MSD/BraTS is already 1 mm isotropic. Crop offsets are stored so predictions can be pasted back exactly. On the full dataset the crop loses **0 tumour voxels** (checked per case by `prepare_data.py`).
- Output: 3 sigmoid channels — **WT, TC, ET** — for the centre slice. These are overlapping binary regions, so the model uses sigmoid outputs, not softmax.

## Hybrid Swin-Transformer encoder + U-Net decoder (`src/models/swin_unet.py`, `src/models/swin.py`)

```
input 12×192×192
 ├─ stem0  ConvBlock(12→24)                         24×192×192 ──────────────────────────────┐ s0
 ├─ stem1  Conv s2 + ConvBlock(24→32)               32×96×96   ───────────────────────┐      │ s1
 └─ Swin encoder                                                                      │      │
     PatchEmbed 4×4 conv, 12→48, LayerNorm          48×48×48 tokens                   │      │
     Stage 1: 2 Swin blocks, C=48,  3 heads         48×48×48  ─────────────────┐ f1   │      │
     PatchMerging (2×2 concat → LN → Linear 4C→2C)                             │      │      │
     Stage 2: 2 Swin blocks, C=96,  6 heads         96×24×24  ──────────┐ f2   │      │      │
     PatchMerging                                                       │      │      │      │
     Stage 3: 2 Swin blocks, C=192, 12 heads        192×12×12 ─[TSA3]─┐ │ f3   │      │      │
     PatchMerging                                                     │ │      │      │      │
     Stage 4: 2 Swin blocks, C=384, 24 heads        384×6×6   ─[TSA4]┐│ │      │      │      │
 Decoder                                                             ││ │      │      │      │
     up4: ConvT 2× (384→192) ⊕ f3 → ConvBlock       192×12×12  ◄─────┘┘ │      │      │      │
     up3: ConvT 2× (192→96)  ⊕ f2 → ConvBlock       96×24×24   ◄────────┘      │      │      │
     up2: ConvT 2× (96→48)   ⊕ f1 → ConvBlock       48×48×48   ◄───────────────┘      │      │
     up1: ConvT 2× (48→32)   ⊕ s1 → ConvBlock       32×96×96   ◄──────────────────────┘      │
     up0: ConvT 2× (32→24)   ⊕ s0 → ConvBlock       24×192×192 ◄─────────────────────────────┘
     head: 1×1 conv 24→3                            3×192×192  (WT, TC, ET logits)
```

**Swin block** (pre-norm): `x + DropPath(W-MSA/SW-MSA(LN(x)))`, then `x + DropPath(MLP(LN(x)))`, with MLP ratio 4 and GELU.

**Window attention:**
- window **6×6** (36 tokens), learned **relative position bias** table of (2·6−1)² × heads;
- every second block uses a **cyclic shift** of 3 with the standard region mask, so attention never crosses wrapped boundaries (`test_shift_mask_blocks_cross_region_attention`);
- stage 4 (6×6 map = one window) uses no shift, following the original Swin rule for resolution ≤ window;
- attention is computed by `F.scaled_dot_product_attention`, with bias and mask passed as an additive mask, so PyTorch can choose its memory-efficient kernel.

**Stochastic depth** rises linearly from 0 to 0.1 across the 8 blocks.

**ConvBlock:** two 3×3 convolutions with InstanceNorm and LeakyReLU, plus a residual 1×1 projection.

### Reduction relative to Swin-T (recorded, deliberate)

| | Swin-T (Liu et al.) | This encoder |
|---|---|---|
| embed dim C | 96 | **48** |
| depths | 2-2-6-2 | **2-2-2-2** |
| heads | 3-6-12-24 | 3-6-12-24 |
| window | 7 | **6** (192/4 = 48 must be divisible at every stage: 48, 24, 12, 6) |
| params | ~28 M | **5.13 M** (encoder only) |
| pretraining | ImageNet | **none** (12-channel MRI input; trained from scratch) |

Reason: comparable capacity to the U-Net baseline (≈7–8 M params) on a 6 GB laptop GPU and a training budget of about an hour per experiment.

### Parameters

| Component | Params |
|---|---|
| Conv stem (stem0+stem1) | 0.034 M |
| Swin encoder | 5.130 M |
| Decoder (up4..up0 + head) | 1.849 M |
| **Swin-UNet total (E2/E3)** | **7.013 M** |
| TSA on stage 3 (C=192) | 0.445 M |
| TSA on stage 4 (C=384) | 1.480 M |
| **Swin-UNet + TSA (E4)** | **8.938 M** (+ 98×768 frozen text-token buffer) |
| Swin-UNet + TSA learned tokens (E5) | 9.013 M (98×768 tokens are trainable) |
| U-Net baseline (E1), 5 levels, 32–512 ch | 8.117 M |

### Memory and throughput (RTX 4050 Laptop 6 GB, bf16 autocast, batch 16, 192², training step incl. backward)

| Model | Peak memory | Train slices/s | Inference slices/s |
|---|---|---|---|
| U-Net | 1.17 GB | 140 | 433 |
| Swin-UNet | 1.12 GB | 122 | 445 |
| Swin-UNet + TSA | 1.17 GB | 125 | 429 |

Memory headroom was ample, so gradient checkpointing (implemented, `model.grad_checkpoint: true`) was **not** enabled.

## Text-Spatial Attention (`src/attention/text_spatial.py`)

Applied to the two deepest encoder outputs (f3: 144 tokens × 192 dims; f4: 36 tokens × 384 dims) before they enter the decoder.

```
X  = flatten(F)                                  B × HW × C
T' = LayerNorm(Linear_768→C(T))                  B × 98 × C      (T = frozen text tokens)
Q  = Linear(LN(X)),  K,V = Linear(T')            8 heads
A  = softmax(Q Kᵀ / √d) V                        (padding-masked; SDPA kernel)
X1 = X  + tanh(g₁) · Linear(A)                   gated residual, g₁ init 0.1
X2 = X1 + tanh(g₂) · MLP(LN(X1))                 gated residual, g₂ init 0.1
F' = reshape(X2) → decoder skip / bottleneck
```

**Text input (E4).** Each of the three fixed definitions of WT/TC/ET (`src/attention/text_prompts.py`) is encoded by frozen `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`. The last-layer token states, including [CLS] and [SEP], are concatenated into **98 tokens × 768**. The text is identical for every scan, so it carries class semantics but **no patient information**. It is a controlled experimental input, not paired supervision.

**Control (E5).** The same module, with the 98×768 tokens replaced by freely learned parameters. Comparing E4 with E5 isolates the contribution of text-derived content from that of the extra cross-attention capacity. Comparing E4 with E3 conflates the two.

**Verification:**
- unit tests check attention rows summing to 1, masked tokens receiving zero weight, SDPA equalling the explicit path, gradients reaching every parameter, and outputs changing when the text is replaced;
- after training, `scripts/evaluate.py` measures how predictions and Dice change when the tokens are zeroed, shuffled or replaced with random tokens (`text_sensitivity_test.json`).

## Losses (`src/losses/dice_focal.py`)

- **Dice** (batch-level, per region, smooth s = 1): `1 − (2Σpg + s)/(Σp + Σg + s)`, summed over batch and pixels, then averaged over WT/TC/ET.
- **Focal** (sigmoid, γ = 2, no α): `−(1−p_t)^γ log p_t`, computed from `BCE-with-logits` so it stays stable for extreme logits (tested at ±1e4).
- **Dice+Focal** (E3–E5) = 1·Dice + 1·Focal. **Dice+BCE** baseline (E1, E2) = 1·Dice + 1·BCE.
- Why these suit imbalanced masks: tumour pixels are about 1% of the volume and ET far less. Dice is a normalised overlap, so it is insensitive to the dominant background. The focal term suppresses the loss from easy, confidently classified background pixels, which focuses the per-pixel gradient on the uncertain tumour boundary. Batch-level Dice avoids the 0/0 instability that per-slice Dice has on slices where a region is absent.
