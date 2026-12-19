# Part 8 — Important Technical Concepts Explained

This part teaches every idea you need to understand the project, one at a time. The order matters: each concept only uses ideas that were taught before it. The first group is about **medical images and data**, the second about **deep learning**, the third about **training and evaluation**, and the last about **software engineering** (APIs, concurrency, Docker and so on).

Every concept follows the same eight-step structure:

1. Simple definition
2. Real-world analogy
3. Why it exists
4. How it works internally
5. Why it matters in this project
6. Where it is used in the codebase
7. Example from this project
8. Common interview questions

> **Key idea:** You do not need to memorise formulas. For each concept, aim to be able to explain *what problem it solves* and *where it lives in this repository*. That is what interviewers test.

---

## Concept 1: MRI volumes, voxels and the NIfTI format

### 1. Simple definition

An **MRI scan** of the head is not one picture. It is a **3D block of numbers**, called a **volume**. Each number describes how bright one tiny cube of tissue looks. That tiny cube is called a **voxel** ("volume pixel"). **NIfTI** (`.nii` or compressed `.nii.gz`) is the standard file format used in neuroimaging research to store such a volume together with information about its geometry.

### 2. Real-world analogy

Think of a loaf of sliced bread. Each slice is a 2D picture. The whole loaf is the 3D volume. A voxel is one crumb-sized cube in the loaf. The NIfTI file is the loaf plus a label on the bag that says "each slice is 1 mm thick, and the loaf faces this way".

### 3. Why it exists

A doctor needs to see the tumour from every direction. A single 2D photo cannot show depth, so MRI machines capture many slices and stack them. Researchers need a common file format so that every tool (Python, viewers, other labs) can read the same data and know the physical size of each voxel.

### 4. How it works internally

A NIfTI file has two parts:

- a **header** (348 bytes for NIfTI-1, 540 bytes for NIfTI-2) that stores the array shape, the data type, the **voxel spacing** (for example 1 mm × 1 mm × 1 mm) and the **affine**;
- the **voxel data** itself, a long list of numbers.

The **affine** is a 4×4 matrix. It converts a voxel index `(i, j, k)` into a real-world position in millimetres. If two scans have the same affine, voxel `(100, 120, 70)` in one is exactly the same point in the head as voxel `(100, 120, 70)` in the other. That property is called being **co-registered**.

There are four different MRI "settings" (called **modalities** or sequences) in this project. Each one makes different tissues bright:

| Modality | What it highlights (simplified) |
|---|---|
| T1 | General anatomy |
| T1ce (T1 with contrast agent) | Areas where the contrast leaks in: **enhancing tumour** |
| T2 | Fluid and tissue changes |
| FLAIR | Swelling (**edema**) around the tumour, with normal fluid suppressed |

No single modality shows everything. That is why the model receives all four.

### 5. Why it matters in this project

Every input and output of the system is a NIfTI volume. The data set (MSD Task01) stores each patient as one **4D** file: a 240×240×155 volume with 4 channels (one per modality). The web app also accepts four separate 3D files, BraTS style. The predicted segmentation is written back as a NIfTI file so that it can be opened in any medical viewer.

The project depends on the volumes being co-registered. If a user uploads a T2 scan that is shifted relative to the T1 scan, the four channels would describe different points of the head and the model would be fed nonsense. So the code **checks that all affines agree** and refuses the upload otherwise.

### 6. Where it is used in the codebase

- `src/data/preprocess.py`: `load_msd_case` (4D file), `load_separate_modalities` (4 files, with shape and affine checks), `validate_volumes`.
- `src/data/preprocess.py`: the constant `MSD_CHANNEL_ORDER = {"flair": 0, "t1": 1, "t1ce": 2, "t2": 3}`.
- `backend/app/main.py`: `_save_upload` checks the NIfTI header size field.
- `backend/app/service.py`: `nib.save(nib.Nifti1Image(r["labelmap"], affine), ...)` writes the result.

### 7. Example from this project

The upload check reads the first four bytes of the (decompressed) file. In a valid NIfTI file these bytes hold the number 348 or 540:

```python
# backend/app/main.py, _save_upload
# NIfTI-1 / NIfTI-2 header size field (sizeof_hdr = 348 or 540), either endianness
if len(head) < 4 or {int.from_bytes(head, "little"),
                     int.from_bytes(head, "big")}.isdisjoint({348, 540}):
    raise HTTPException(400, f"{name}: not a valid NIfTI file")
```

And the co-registration check:

```python
# src/data/preprocess.py, load_separate_modalities
if not np.allclose(im.affine, affine, atol=1e-3):
    raise ValidationError(f"{m}: affine differs from other modalities "
                          "(not co-registered)")
```

Every MSD volume is 240×240×155 voxels at 1 mm spacing, so one voxel is 1 mm³ and 1000 voxels make 1 millilitre. The report uses exactly this to turn voxel counts into mL.

### 8. Common interview questions

- **What is a voxel?** A 3D pixel: one small cube of the scanned volume with one intensity value.
- **What is the affine for?** It maps voxel indices to millimetre positions, so you can check alignment and compute physical sizes.
- **Why four modalities?** Each makes different tumour parts visible; the model needs all of them to separate edema, core and enhancing tumour.
- **How do you detect a non-NIfTI upload?** By checking the header-size field (348/540) after optional gzip decompression, before parsing.

---

## Concept 2: Image segmentation and masks

### 1. Simple definition

**Segmentation** means labelling every pixel (or voxel) of an image with a class. The output is a **mask**: an image of the same size where each value says "this voxel belongs to class X". A **binary mask** only has 0 (no) and 1 (yes).

### 2. Real-world analogy

Imagine colouring a printed map: you take a highlighter and colour every square of the map that is forest. The coloured sheet is the forest mask. Classification would only say "this map contains a forest"; segmentation says exactly **where**.

### 3. Why it exists

Doctors need the **size and shape** of the tumour, not just "tumour: yes". Volume and extent come only from a voxel-level outline. Drawing that outline by hand on 155 slices takes a long time and two experts rarely draw exactly the same line.

### 4. How it works internally

The model outputs one number per voxel per class. A **sigmoid** function squeezes that number into a probability between 0 and 1. Voxels with probability above a **threshold** (0.5 here) become 1 in the mask.

Brain tumours are described with **nested regions** in the BraTS challenge:

- **ET (enhancing tumour)**: label 4;
- **TC (tumour core)** = necrotic/non-enhancing core (label 1) + ET;
- **WT (whole tumour)** = TC + edema (label 2).

So ET ⊆ TC ⊆ WT. Because the regions overlap, each voxel can be in several regions at once. That is why the model has **three independent sigmoid outputs** instead of one softmax over exclusive classes.

![Figure: MSD labels, BraTS labels and the three nested evaluation regions](ARCHITECTURE_DIAGRAMS/d16_labels.mmd)

The diagram shows the two label conventions and how they turn into regions. On the left, the MSD files number the classes 1 = edema, 2 = non-enhancing tumour, 3 = enhancing tumour. The project converts them to the BraTS numbering in the middle (edema = 2, necrotic/non-enhancing = 1, enhancing = 4). On the right, the arrows show which BraTS labels make up each evaluation region: label 4 belongs to all three regions, label 1 to WT and TC, label 2 only to WT.

### 5. Why it matters in this project

The whole project is a segmentation system. The data loader, the loss, the metrics, the report and the viewer colours are all built around these three nested binary masks.

### 6. Where it is used in the codebase

- `src/data/labels.py`: `msd_to_brats`, `brats_to_regions`, `regions_to_brats`.
- `src/inference/predictor.py`: thresholding and hierarchy enforcement.
- `frontend/src/components/SliceViewer.tsx`: `colorize` paints WT yellow, TC red, ET blue.

### 7. Example from this project

```python
# src/data/labels.py
def brats_to_regions(seg):
    seg = np.asarray(seg)
    wt = (seg == 1) | (seg == 2) | (seg == 4)
    tc = (seg == 1) | (seg == 4)
    et = seg == 4
    return np.stack([wt, tc, et]).astype(np.uint8)
```

Input: a label map of shape `(X, Y, Z)` with values 0, 1, 2, 4. Output: shape `(3, X, Y, Z)`, one binary mask per region.

### 8. Common interview questions

- **Why sigmoid and not softmax?** The regions overlap (a label-4 voxel is in WT, TC and ET), so each region is an independent yes/no question.
- **What are WT, TC, ET?** Whole tumour, tumour core, enhancing tumour; nested regions from the BraTS challenge.
- **What is a mask?** An array the same size as the image whose values mark class membership per voxel.

---

## Concept 3: Tensors and array shapes

### 1. Simple definition

A **tensor** is a multi-dimensional grid of numbers. A list is a 1D tensor, a table is 2D, a stack of tables is 3D, and so on. The **shape** lists the size of each dimension, for example `(16, 12, 192, 192)`.

### 2. Real-world analogy

A spreadsheet is 2D (rows × columns). A workbook of identical spreadsheets is 3D (sheets × rows × columns). A shelf of such workbooks is 4D.

### 3. Why it exists

Deep learning libraries (here **PyTorch**) do math on whole grids at once, very fast, especially on a **GPU** (graphics card). Keeping data in tensors with a known shape lets one line of code process a whole batch of images.

### 4. How it works internally

PyTorch image tensors use the order `(B, C, H, W)`:

- **B** = batch size (how many images at once);
- **C** = channels (for example the 12 input channels);
- **H, W** = height and width.

NumPy arrays are the CPU equivalent; `torch.from_numpy` turns one into the other. Operations like `permute`, `view`/`reshape`, `flatten` and `transpose` rearrange dimensions without changing the numbers.

### 5. Why it matters in this project

Most bugs in this kind of code are shape bugs. Reading the code is much easier once you can follow the shapes. The key shapes:

| Object | Shape | Where |
|---|---|---|
| One modality volume | `(240, 240, 155)` | after loading |
| Preprocessed case | `(Zk, 4, 192, 192)` | `preprocess_case` |
| One model input | `(12, 192, 192)` | `context_stack` |
| A training batch | `(16, 12, 192, 192)` | trainer |
| Model output (logits) | `(16, 3, 192, 192)` | `SwinUNet.forward` |
| Probabilities per case | `(3, 240, 240, 155)` | after `uncrop` |
| Swin tokens | `(B, H, W, C)` | `src/models/swin.py` |

`Zk` is the number of axial slices that contain brain (it varies per patient).

### 6. Where it is used in the codebase

Everywhere in `src/`. Shape comments are written next to key lines, for example in `src/models/swin.py` (`"""(B, H, W, C) -> (B, nW, w*w, C)"""`).

### 7. Example from this project

```python
# src/data/preprocess.py, preprocess_case
img = crop_pad(norm)  # (4, crop, crop, Zk)
img = np.ascontiguousarray(np.transpose(img, (3, 0, 1, 2)))  # (Zk, 4, crop, crop)
```

The volume is stored as `(modality, X, Y, Z)`. Training wants "slice first" so that `img[z]` is one axial slice with its 4 modalities. `transpose(3, 0, 1, 2)` moves the Z axis to the front. `ascontiguousarray` makes the memory layout match the new order, which keeps later reads fast.

### 8. Common interview questions

- **What does (B, C, H, W) mean?** Batch, channels, height, width: PyTorch's image layout.
- **Why 12 input channels?** 3 neighbouring slices × 4 modalities.
- **What does `permute` do?** Reorders dimensions without copying values (the data may need `.contiguous()` afterwards).

---

## Concept 4: Neural networks and training

### 1. Simple definition

A **neural network** is a large function with millions of adjustable numbers called **weights** (or **parameters**). **Training** means adjusting those weights, using many examples with known answers, until the function produces good answers.

### 2. Real-world analogy

A new radiology trainee looks at thousands of scans that an expert has already outlined. After each attempt, the expert shows the differences ("you missed this part"). The trainee adjusts slightly. After enough practice, the trainee outlines tumours well on scans never seen before.

### 3. Why it exists

Nobody can write explicit rules like "if pixel brightness > 0.7 and the neighbour is darker, it is tumour". Real images vary too much. A network learns these rules from data instead.

### 4. How it works internally

One training step has four stages:

1. **Forward pass**: feed a batch of inputs through the network and get predictions (logits).
2. **Loss**: a single number measuring how wrong the predictions are (Concept 12).
3. **Backpropagation**: PyTorch computes, for every weight, the **gradient**: in which direction and by how much changing that weight would reduce the loss. This uses the chain rule of calculus automatically (`loss.backward()`).
4. **Optimiser step**: move every weight a small step against its gradient (**gradient descent**). The step size is the **learning rate**.

Repeating this for thousands of batches is training. One pass over the planned amount of data is called an **epoch**. In this project an epoch is defined as 6000 sampled slices.

### 5. Why it matters in this project

All five experiments (E1–E5) are trained with the same loop. The deployed model is the result of 40 epochs of this loop for E3, picked at epoch 32 where validation was best.

### 6. Where it is used in the codebase

`src/training/trainer.py`, method `Trainer.train`. Models are in `src/models/`. Losses in `src/losses/dice_focal.py`.

### 7. Example from this project

```python
# src/training/trainer.py, Trainer.train (inner loop, simplified)
with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
    logits = self.model(x)                       # 1. forward
loss, parts = self.loss_fn(logits, y)            # 2. loss
(loss / t["grad_accum"]).backward()              # 3. backpropagation
if (i + 1) % t["grad_accum"] == 0:
    torch.nn.utils.clip_grad_norm_(self.model.parameters(), t["grad_clip"])
    self.opt.step()                              # 4. update weights
    self.sched.step()
    self.opt.zero_grad(set_to_none=True)
```

The deployed Swin-UNet has 7,012,717 trainable parameters.

### 8. Common interview questions

- **What is backpropagation?** Automatic computation of the gradient of the loss with respect to every weight using the chain rule.
- **What is an epoch here?** 6000 randomly sampled training slices (60% containing tumour), re-drawn every epoch.
- **Why `zero_grad`?** PyTorch adds gradients up across calls; they must be reset after each optimiser step.

---

## Concept 5: Convolution and CNNs

### 1. Simple definition

A **convolution** slides a small grid of weights (a **kernel**, for example 3×3) across an image and, at each position, computes a weighted sum of the pixels under it. A **CNN** (convolutional neural network) stacks many such layers.

### 2. Real-world analogy

Imagine moving a small magnifying glass with a pattern stencil over a photo. Wherever the photo matches the stencil (say, a vertical edge), you write a high number. One stencil finds edges, another finds blobs; later layers combine them into "round bright lesion with a dark centre".

### 3. Why it exists

Images have **local structure**: a pixel is mostly related to its neighbours. Convolutions exploit this and reuse the same small kernel everywhere, so they need far fewer weights than connecting every pixel to every other pixel.

### 4. How it works internally

- A 3×3 kernel over C input channels has 9×C weights per output channel.
- **Stride 2** skips every other position and halves the image size.
- **Padding** adds a border of zeros so the output keeps the input size.
- **Max pooling** keeps the largest value in each 2×2 block, halving the size.
- A **transposed convolution** with stride 2 does the reverse: it doubles the size (used in decoders).
- After a convolution come a **normalisation** layer (Concept 11) and a **non-linearity** such as LeakyReLU (which keeps positive values and scales negative values by 0.01). Without non-linearities, stacked layers would collapse into one linear function.
- A **residual connection** adds the block's input to its output, so the block only has to learn a correction. This makes deep networks easier to train.

### 5. Why it matters in this project

The U-Net baseline (E1) is fully convolutional. The Swin-UNet uses convolutions too: in its stem (full- and half-resolution skip features), in patch embedding (a 4×4 stride-4 convolution) and in its whole decoder.

### 6. Where it is used in the codebase

`src/models/blocks.py` (`ConvBlock`, `UpBlock`), `src/models/unet.py`, `src/models/swin_unet.py` (`stem0`, `stem1`, decoder), `src/models/swin.py` (`PatchEmbed`).

### 7. Example from this project

```python
# src/models/blocks.py
class ConvBlock(nn.Module):
    """Two 3x3 convs with InstanceNorm + LeakyReLU and a residual projection."""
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
            nn.Conv2d(cin, cout, 1, bias=False), nn.InstanceNorm2d(cout, affine=True))
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))
```

`bias=False` is used because the normalisation right after the convolution would cancel any bias anyway. The 1×1 convolution in `skip` only exists to change the channel count when input and output differ, so that the residual addition is possible.

### 8. Common interview questions

- **Why 3×3 kernels?** Small, cheap, and stacking two of them sees a 5×5 area with fewer weights.
- **What is a residual connection?** Adding the input to the output so the layer learns a correction; it stabilises training.
- **How does a decoder upsample?** With a stride-2 transposed convolution (`nn.ConvTranspose2d(cin, cout, 2, stride=2)`).

---

## Concept 6: U-Net — encoder, decoder and skip connections

### 1. Simple definition

A **U-Net** is a segmentation network shaped like a "U". The left side (the **encoder**) shrinks the image step by step to understand *what* is in it. The right side (the **decoder**) grows it back to full size to decide *where* things are. **Skip connections** pass detailed features straight across from each encoder level to the matching decoder level.

### 2. Real-world analogy

You summarise a long document into one page (encoder) to understand the story, then rewrite the full document from the summary (decoder). To keep exact names and dates, you keep sticky notes from each original page and glue them back in while rewriting (skip connections).

### 3. Why it exists

Shrinking the image lets the network see large context cheaply, but it loses fine detail like exact boundaries. Segmentation needs both. Skip connections give the decoder the sharp details back.

### 4. How it works internally

The baseline in `src/models/unet.py` has 5 levels with channels 32, 64, 128, 256, 512. At each level: a `ConvBlock`, then 2×2 max pooling (halving 192 → 96 → 48 → 24 → 12). The decoder uses `UpBlock`: transposed convolution ×2, concatenate the saved encoder feature map (the skip), then a `ConvBlock`. A final 1×1 convolution produces 3 output channels (WT, TC, ET).

### 5. Why it matters in this project

U-Net is the standard medical segmentation architecture, so it is the **baseline (E1)**: every new idea must beat it to be worth anything. The Swin-UNet keeps the U-Net **decoder** and replaces most of the encoder with a transformer.

### 6. Where it is used in the codebase

`src/models/unet.py` (`UNet2D`), `src/models/blocks.py` (`UpBlock`), and the decoder of `src/models/swin_unet.py`.

### 7. Example from this project

```python
# src/models/unet.py, UNet2D.forward
def forward(self, x, text=None):
    skips = []
    for i, enc in enumerate(self.enc):
        x = enc(x)
        if i < len(self.enc) - 1:
            skips.append(x)      # remember detail before shrinking
            x = self.pool(x)
    for dec, s in zip(self.dec, reversed(skips)):
        x = dec(x, s)            # upsample, concat skip, refine
    return self.head(x)
```

The baseline has 8,117,187 parameters, slightly more than the Swin-UNet (7,012,717). That was deliberate, so the comparison is not "big model vs small model".

### 8. Common interview questions

- **What do skip connections do?** Pass high-resolution features to the decoder so boundaries stay sharp.
- **Why is U-Net the baseline?** It is the de facto standard in medical segmentation; a new architecture must beat it.
- **How many levels and channels in E1?** 5 levels, 32 → 512 channels, 8.1 M parameters.

---

## Concept 7: Attention and transformers

### 1. Simple definition

**Attention** lets every element of a sequence look at every other element and decide how much each one matters to it. A **transformer** is a network built mainly from attention layers. In images, the "elements" are **tokens**: small patches of the image turned into vectors.

### 2. Real-world analogy

In a meeting, each person (token) asks a question (**query**). Every other person has a name badge describing their expertise (**key**) and actual knowledge (**value**). You listen most to people whose badge matches your question, and combine what they say. Multi-head attention is holding several such conversations in parallel, each about a different topic.

### 3. Why it exists

A convolution only looks at a small neighbourhood. To relate distant parts of an image (for example the left and right hemisphere, or the edge of the edema and the tumour core), a CNN must stack many layers. Attention connects any two positions in one step.

### 4. How it works internally

For each token vector `x`, three learned linear layers make:

- a **query** Q (what am I looking for?),
- a **key** K (what do I contain?),
- a **value** V (what will I pass on?).

The attention output is

```text
Attention(Q, K, V) = softmax( Q K^T / sqrt(d) ) V
```

- `Q K^T` scores how well every query matches every key.
- Dividing by `sqrt(d)` (d = vector size per head) keeps the scores in a sensible range.
- **softmax** turns each row of scores into weights that are positive and sum to 1.
- Multiplying by V gives a weighted average of the values.

**Multi-head** attention splits the channels into several heads (for example 3, 6, 12 or 24) that attend independently, then concatenates the results and applies an output projection.

A **transformer block** wraps attention with a **LayerNorm** before it, a residual connection around it, and then a small two-layer **MLP** (feed-forward network with GELU activation), also with LayerNorm and residual. This is the "pre-norm" design used in this project.

Cost: plain attention over N tokens compares N × N pairs. For a 48×48 token map that is 2304 tokens and about 5.3 million pairs per head per image, which is too expensive. The Swin Transformer (next concept) solves this.

### 5. Why it matters in this project

The project's main architectural question is: *does a transformer encoder (better long-range context) beat a pure CNN encoder on this task?* That is the E2 vs E1 comparison.

### 6. Where it is used in the codebase

`src/models/swin.py` (`WindowAttention`, `SwinBlock`) and `src/attention/text_spatial.py` (cross-attention, Concept 9).

### 7. Example from this project

```python
# src/models/swin.py, WindowAttention.forward (core lines)
qkv = self.qkv(x).view(B, nW, N, 3, self.heads, C // self.heads)
qkv = qkv.permute(3, 0, 1, 4, 2, 5)
q, k, v = qkv[0], qkv[1], qkv[2]  # (B, nW, h, N, d)
# ...
out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask.to(q.dtype))
```

One `nn.Linear(dim, dim * 3)` produces Q, K and V together (one matrix multiply instead of three). `F.scaled_dot_product_attention` (SDPA) computes `softmax(QK^T/sqrt(d) + mask) V` with an optimised kernel.

### 8. Common interview questions

- **What are Q, K, V?** Learned projections: queries ask, keys are matched against queries, values are what gets mixed.
- **Why divide by sqrt(d)?** To stop dot products growing with dimension and saturating the softmax.
- **What is the cost of self-attention?** Quadratic in the number of tokens.
- **What is multi-head attention?** Several attention computations on split channels, run in parallel and combined.

---

## Concept 8: The Swin Transformer

### 1. Simple definition

**Swin** ("Shifted window") is a transformer designed for images. It computes attention only **inside small windows** (here 6×6 tokens), **shifts** the windows in every second block so information can flow between neighbouring windows, and **merges patches** between stages to build a multi-scale pyramid, like a CNN.

### 2. Real-world analogy

A large office is split into small team rooms (windows); people only talk inside their room, which is fast. Every other hour, the room walls move by half a room (shifted windows), so people now share a room with members of the neighbouring team and ideas spread across the building. Every few hours, teams of four merge into one department with a broader view (patch merging).

### 3. Why it exists

Global attention is too expensive for images (Concept 7). Window attention makes the cost **linear** in image size: with 6×6 windows, each token only compares with 36 tokens. Shifting restores communication between windows. Merging gives coarse, wide-view features needed by a U-Net decoder.

### 4. How it works internally

The encoder (`SwinEncoder`) works as follows:

1. **Patch embedding**: a 4×4 convolution with stride 4 turns the 12×192×192 input into a 48×48 grid of tokens, each a vector of 48 numbers.
2. **Four stages** of 2 Swin blocks each:

   | Stage | Tokens | Channels C | Heads |
   |---|---|---|---|
   | 1 | 48×48 | 48 | 3 |
   | 2 | 24×24 | 96 | 6 |
   | 3 | 12×12 | 192 | 12 |
   | 4 | 6×6 | 384 | 24 |

3. **Window partition**: the token grid is cut into 6×6 windows (an 48×48 grid gives 64 windows).
4. **Shifted windows**: in the second block of a stage, the whole grid is rolled by 3 tokens (`torch.roll`) before partitioning, then rolled back after attention. Rolling wraps tokens from the bottom edge to the top. Those wrapped tokens are not real neighbours, so an **attention mask** adds −10000 to their scores, which makes their softmax weight effectively zero.
5. **Relative position bias**: attention alone ignores where tokens are. Swin adds a learned number to each attention score that depends on the *relative offset* between the two tokens (from −5 to +5 in each direction, so 11×11 = 121 possible offsets per head).
6. **Patch merging**: concatenate each 2×2 group of tokens (4C channels), apply LayerNorm, then a linear layer to 2C. The grid halves; the channels double.
7. **Stochastic depth** (DropPath): during training, a block's residual branch is randomly skipped for a whole sample, with probability rising linearly from 0 to 0.1 across the 8 blocks. This regularises training.

At stage 4 the grid (6×6) equals one window, so shifting would do nothing useful; the code turns the shift off there (`shift = window // 2 if res > window else 0`).

The original Swin-T uses window 7. Here 192/4 = 48, and 48, 24, 12, 6 are all divisible by 6 but not by 7, so the window is 6.

### 5. Why it matters in this project

The Swin encoder was **implemented from scratch** (not imported), so you must be able to explain each piece. It is the "transformer" in the project title.

### 6. Where it is used in the codebase

`src/models/swin.py`: `window_partition`, `window_reverse`, `WindowAttention`, `SwinBlock` (`_shift_mask`, `forward`), `PatchMerging`, `PatchEmbed`, `SwinEncoder`, `DropPath`. Tests: `tests/test_models.py` (`test_window_partition_roundtrip`, `test_swin_feature_pyramid`, `test_shift_mask_blocks_cross_region_attention`).

### 7. Example from this project

```python
# src/models/swin.py, SwinBlock.forward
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
```

The test `test_swin_feature_pyramid` proves the output shapes are `(48,48,48), (96,24,24), (192,12,12), (384,6,6)` and that stage 1 really alternates shift 0 and 3 while stage 4 uses no shift.

### 8. Common interview questions

- **Why windows?** To make attention cost linear in image size instead of quadratic.
- **Why shift?** So information crosses window borders; the mask prevents wrapped (non-adjacent) tokens from attending to each other.
- **What is relative position bias?** A learned per-head bias added to attention scores based on the relative offset of two tokens.
- **Why window 6, not 7?** Every stage's resolution (48, 24, 12, 6) must be divisible by the window size.
- **How big is your Swin vs Swin-T?** Embed 48 vs 96, depths 2-2-2-2 vs 2-2-6-2, no pretraining; 5.13 M encoder parameters vs about 28 M.

---

## Concept 9: Cross-attention, Text-Spatial Attention (TSA) and gating

### 1. Simple definition

**Cross-attention** is attention where the queries come from one source and the keys/values from another. In this project's **Text-Spatial Attention (TSA)**, the queries are image tokens and the keys/values are **text tokens**. **Gating** means multiplying the new information by a learned scalar so the network can decide how much of it to let in.

### 2. Real-world analogy

A student looking at a scan (image tokens) keeps a textbook open (text tokens) and, for each part of the scan, looks up the most relevant textbook sentence. The gate is how much the student trusts the textbook: it starts low ("mostly trust my eyes") and can grow if the textbook helps.

### 3. Why it exists

Vision-language research suggests that text describing the target (for example a radiology report) can guide segmentation. TSA is the project's controlled test of that idea.

### 4. How it works internally

From `src/attention/text_spatial.py`:

1. Flatten the feature map `(B, C, H, W)` into `HW` tokens: `X` with shape `(B, HW, C)`.
2. Project the 768-dimensional text tokens to C dims with Linear + LayerNorm: `T'`.
3. `Q = Linear(LayerNorm(X))`, `K, V = Linear(T')`, 8 heads.
4. `A = softmax(Q K^T / sqrt(d)) V`, with masked (padding) text tokens given score −∞.
5. `X1 = X + tanh(g1) * Linear(A)` — gated residual, `g1` starts at 0.1.
6. `X2 = X1 + tanh(g2) * MLP(LayerNorm(X1))` — second gated residual.
7. Reshape back to `(B, C, H, W)`.

`tanh(0.1) ≈ 0.0997`, so at the start the module adds only about 10% of its output: the network begins close to the plain Swin-UNet, but the gates still receive gradient from step 0 (a gate of exactly 0 would start the module "off" and some formulations then learn slowly).

TSA is applied at stage 3 (`f3`, 144 tokens × 192 channels) and stage 4 (`f4`, 36 tokens × 384 channels).

**Where the text comes from** [[IMPLEMENTED]]: three fixed sentences that define WT, TC and ET (`src/attention/text_prompts.py`) were encoded **once, offline**, by a frozen biomedical BERT model (`scripts/make_text_embeddings.py`). The 98 resulting token vectors (768 numbers each) are saved in `artifacts/text/region_text_embeddings.pt` and stored inside the model as a non-trainable buffer (`TextTokens`). The same text is used for every patient.

**Control experiment (E5)** [[IMPLEMENTED]]: `LearnedTokens` replaces the text with 98×768 freely learned numbers. Same module, same capacity, no text content.

![Figure: the Text-Spatial Attention module](ARCHITECTURE_DIAGRAMS/d11_tsa.mmd)

The diagram follows one feature map through TSA. On the left, the image feature map is flattened into tokens; separately, the 98 text (or learned) tokens are projected to the same width. The image tokens make the queries, the text tokens make the keys and values, and the attention block mixes them. The two "X1" and "X2" boxes are the gated residual additions, and the last box reshapes the result back into a feature map for the decoder.

### 5. Why it matters in this project

TSA is the project's research question, and its honest answer is negative. With fixed, non-patient-specific text, E4 was **significantly worse** than both E3 (no TSA, +0.015 mean Dice, 95% CI [+0.005, +0.023]) and E5 (learned tokens, +0.015). A sensitivity test showed the trained E4 model essentially **ignores** the text: replacing it with zeros, shuffled tokens or random vectors changed fewer than 0.5% of WT voxels and Dice by at most 0.0002. The deployed model (E3) contains no TSA at all.

### 6. Where it is used in the codebase

`src/attention/text_spatial.py` (`TextSpatialAttention`, `TextTokens`, `LearnedTokens`), `src/attention/text_prompts.py`, `src/models/swin_unet.py` (`tsa3`, `tsa4`, `text_override`), `scripts/make_text_embeddings.py`, `scripts/evaluate.py` (text sensitivity), configs `e4_swin_tsa_text.yaml` and `e5_swin_tsa_learned.yaml`.

### 7. Example from this project

```python
# src/attention/text_spatial.py, TextSpatialAttention.forward (end)
a = a.transpose(1, 2).reshape(B, -1, C)
x = x + torch.tanh(self.gate_attn) * self.o(a)
x = x + torch.tanh(self.gate_ff) * self.ff(self.norm_ff(x))
return x.transpose(1, 2).reshape(B, C, H, W)
```

The trainer logs `tanh(gate)` values every epoch for TSA models (`rec["tsa_gates"]` in `trainer.py`), so you can see how much each gate opened.

### 8. Common interview questions

- **Self- vs cross-attention?** Self: Q, K, V from the same tokens. Cross: Q from one source (image), K/V from another (text).
- **Why gate the residual?** To start near identity and let the network learn how much of the new path to use.
- **Why did text not help?** The text is identical for every patient, so it carries no case-specific information; at best it is a fixed prior, and the model learned to ignore it.
- **Why the learned-token control?** To separate "extra attention capacity" from "text content". E5 ties E3, E4 is worse, so text content did not help.

---

## Concept 10: 2.5D context

### 1. Simple definition

A **2D** model looks at one slice. A **3D** model looks at a whole block of slices. A **2.5D** model is in between: it predicts one slice but receives that slice **plus its neighbours** as extra input channels.

### 2. Real-world analogy

To understand one frame of a film, it helps to see the frame just before and just after it. You do not need the whole film.

### 3. Why it exists

Tumours are 3D objects, so neighbouring slices help to tell a real lesion from noise. But full 3D networks need much more GPU memory. On a 6 GB laptop GPU, 2.5D gives some 3D context at roughly 2D cost.

### 4. How it works internally

For centre slice `z`, take slices `z−1, z, z+1` of all 4 modalities and stack them into 12 channels, slice by slice: `[t1, t1ce, t2, flair]` of `z−1`, then of `z`, then of `z+1`. At the first and last slice the neighbour does not exist, so the edge slice is repeated (**clamping**). The target is only the centre slice's 3 region masks.

### 5. Why it matters in this project

It defines the model input (12×192×192) and explains a stated limitation: through-plane context is only ±1 slice.

### 6. Where it is used in the codebase

`src/data/dataset.py`: `context_stack` (inference and tests) and `SliceDataset._sample` (training). `configs/base.yaml`: `context: 1`. `src/models/__init__.py`: `in_ch = 4 * (2 * cfg["data"]["context"] + 1)`.

### 7. Example from this project

```python
# src/data/dataset.py
def context_stack(img, z, context):
    """img (Zk,4,H,W) -> (4*(2c+1), H, W), slice-major order."""
    zs = np.clip(np.arange(z - context, z + context + 1), 0, img.shape[0] - 1)
    x = img[zs]  # (2c+1, 4, H, W)
    return x.reshape(-1, *x.shape[-2:])
```

The test `test_context_stack_edges` confirms that at `z = 0` slices `[0, 0, 1]` are used.

### 8. Common interview questions

- **Why 2.5D and not 3D?** 6 GB GPU memory and a ~1 hour per experiment budget; 2.5D adds context cheaply.
- **What happens at the volume edges?** Edge slices are replicated (indices clamped).
- **How many input channels with context 2?** 4 × 5 = 20; the code derives it from the config.
