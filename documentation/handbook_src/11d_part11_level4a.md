## Level 4: Deep Implementation

These questions test whether you know the code itself. For each one, picture the function, walk through it, and point out the one non-obvious detail it contains.

### Q77. Walk me through `preprocess_case`.

**Answer:** `preprocess_case` in `src/data/preprocess.py` runs these steps in order:
1. `validate_volumes`: all modalities share one 3D shape; each side is at least 64 voxels and the volume has at least 16 slices; values are finite; no modality is constant; the label shape matches.
2. `resample_if_needed`: resample to 1 mm only if the spacing is off by more than 0.05 mm.
3. Build the brain mask: a voxel is brain if any modality is non-zero. Reject the case if fewer than 1000 brain voxels remain.
4. `normalize`: z-score each modality using brain voxels only, clip to ±5, and set the background to 0.
5. Compute the crop offsets: a 192×192 window centred on the brain bounding box, plus the range of slices that contain brain.
6. Crop, zero-padding if the image is smaller than 192, and transpose to (Zk, 4, 192, 192).
7. Return the image, the cropped segmentation if a label was given, and `CaseMeta`, which stores the offsets.

**Reasoning:** Walk the function in order and give the purpose of each step.

**Concept:** *Z-score normalisation* is (x − mean)/std. MRI intensities have arbitrary units, so normalising makes scans comparable. Computing the statistics only inside the brain stops the large zero background from skewing them.

**Project example:** `_crop_offset` clamps the window start with `np.clip(start, 0, max(size - crop, 0))`. On all 484 cases, `prepare_data` counted 0 tumour voxels lost by cropping.

**Likely follow-ups:**
- *Why store `z_min` and `z_max`?* So `uncrop` can paste predictions back into the right slices. Slices with no brain are never predicted.
- *Why clip at ±5?* It limits the influence of extreme outlier intensities.

**Say it like this:** "It validates, resamples only if needed, builds the brain mask from non-zero voxels, z-scores each modality inside the brain and clips to plus or minus five, then crops 192 by 192 around the brain and keeps only the slices that contain brain. All the offsets go into a metadata object so predictions can be pasted back exactly."

### Q78. How does `uncrop` restore predictions to the original grid?

**Answer:** It takes predictions of shape (C, Zk, 192, 192) or (Zk, 192, 192) and the case metadata. Then it:
1. Allocates an output array of the original shape (X, Y, Z), filled with 0.
2. Moves the slice axis to the end.
3. Writes the crop into `out[..., y0:y0+hy, x0:x0+hx, z_min:z_min+Zk]`.

`hy` and `hx` handle the case where the original image is smaller than 192: any padding added during the crop is cut off again.

**Reasoning:** The key detail is that padding is trimmed through `min(cy, X - y0)`.

**Concept:** An *inverse transform* undoes preprocessing so outputs line up with the inputs voxel for voxel.

**Project example:** `test_preprocess_and_uncrop` pads a phantom into a bigger grid, crops, uncrops and asserts the result exactly equals the original label map.

**Likely follow-ups:**
- *What fills the areas outside the crop?* 0, meaning no tumour. That is valid because there is no brain there.
- *Does it work for probabilities as well as labels?* Yes. It is dtype-agnostic and accepts leading channel dimensions.

**Say it like this:** "It creates an empty array of the original shape and writes the cropped prediction back at the stored offsets. It trims any padding when the image was smaller than the crop. A test round-trips a padded phantom and checks the result is identical."

### Q79. Explain `regions_to_brats` and why the order of assignments matters.

**Answer:** The function starts from zeros, then:
1. sets `out[wt] = 2`;
2. sets `out[tc] = 1`;
3. sets `out[et] = 4`.

Each later assignment overwrites the earlier ones, so the innermost region wins. A voxel predicted as ET is labelled 4 even if the model did not mark it as WT. When you convert back with `brats_to_regions`, that voxel appears in ET, TC and WT. The nesting is guaranteed.

**Reasoning:** The order of assignment is what implements "union" semantics.

**Concept:** *Priority encoding*: when several overlapping flags must be stored in one value, write them in increasing priority.

**Project example:** `test_regions_to_brats_hierarchy` builds three voxels: ET only, TC only and WT only. It asserts their labels are [4, 1, 2].

**Likely follow-ups:**
- *What if the model predicted ET but not WT?* That voxel is added to WT. The approach can only grow the outer regions, never shrink the inner ones.
- *Alternative approach?* Intersection: drop any ET that lies outside TC. Union is the more common choice and the one this project documents.

**Say it like this:** "It writes WT, then TC, then ET into one label map, so the inner region always overwrites the outer. Converting back gives nested masks. In effect, any ET or TC voxel is added to the outer regions."

### Q80. What does `context_stack` do at the volume edges?

**Answer:** For centre slice z and context c, it takes slice indices z−c through z+c and clamps them to the valid range [0, Zk−1]. At z = 0 it therefore uses slices 0, 0, 1, repeating the edge slice. It then reshapes the (3, 4, H, W) block into 12 channels in slice-major order: the 4 modalities of slice z−1, then of slice z, then of slice z+1.

**Reasoning:** Two details matter: edge replication, and the channel order. Training and inference must use the same order.

**Concept:** *Boundary handling by replication* is the same idea as "edge" padding in convolutions.

**Project example:** `test_context_stack_edges` checks that at z = 0 the first two groups of 4 channels are both slice 0. `SliceDataset._sample` uses the same clamping, so training and inference agree.

**Likely follow-ups:**
- *Is the order different between training and inference?* No. Both use slice-major order, and `test_seek_read_matches_full_load` compares the dataset output to `context_stack`.
- *How does GPU augmentation know which channels belong to which modality?* It repeats the per-modality parameters 3 times (`repeat(1, reps)`), which matches slice-major order.

**Say it like this:** "It gathers the slice and its neighbours, clamping indices at the edges so the first and last slices are repeated. Then it flattens slice by slice into twelve channels. The dataset, the predictor and the GPU augmentation all assume that same slice-major order."

### Q81. How does `SliceDataset._read_slices` read data, and why not just use `np.load` or memmap?

**Answer:**
1. `_header` parses the `.npy` header once per file, using `np.lib.format.read_magic` and `read_array_header_1_0` or `_2_0`. It caches the shape, the dtype and the byte offset where the data starts.
2. `_read_slices` opens the file and seeks to `offset + z0 * row_bytes`.
3. It reads `(z1 − z0) * row_bytes` bytes and wraps them with `np.frombuffer`.

Why not the alternatives:
- `np.load` would read the whole volume for every sample.
- `memmap` was tried first. On Windows the mapped pages count toward the process's working set, so RAM use grew by about 10 GB over a long run until the process was killed. Plain reads go through the OS file cache, which the OS can drop when it needs memory.

**Reasoning:** Explain the mechanism and the measured problem it solved.

**Concept:** *Random access into a binary file.* The `.npy` format is a header followed by raw C-ordered data, so row z starts at a fixed, computable offset.

**Project example:** `test_seek_read_matches_full_load` checks the result is identical to a full load for every z.

**Likely follow-ups:**
- *Does it handle Fortran-ordered arrays?* No. It asserts `not fortran`.
- *Is it thread-safe?* Each call opens its own file handle. The header cache is a dict that is written idempotently.

**Say it like this:** "The `.npy` format is a header followed by raw rows, so I parse the header once, then seek straight to the slices I need and read just those bytes. I switched from memmap because on Windows the mapped pages kept growing the process's memory until it got killed. Plain reads stay in the OS cache instead."

### Q82. How does `ThreadedBatchLoader` work?

**Answer:**
1. It splits `epoch_indices` into full batches and drops any incomplete last batch.
2. It submits `_batch(idx)` jobs to a `ThreadPoolExecutor`. Each job loads its samples and stacks them into tensors.
3. It keeps up to `prefetch` futures in a deque. Once the deque is full, it yields the oldest result before submitting more.

This overlaps disk reading with GPU work and keeps the original batch order.

**Reasoning:** Explain both concurrency and ordering. Futures are consumed first-in, first-out.

**Concept:**
- A *future* is a handle to a result that will be ready later.
- A *producer–consumer queue with bounded prefetch* limits how much memory the queue can use.

**Project example:** `threads = loader_threads: 8` in `base.yaml`. `test_threaded_loader_matches_order` checks that batch 1 equals samples 4–8 of `epoch_indices`.

**Likely follow-ups:**
- *Why threads, not processes?* On Windows, each worker process re-imports torch (about 1.7 GB of RAM each). File reads and NumPy release the GIL, so threads work well here.
- *Where does augmentation happen?* On the GPU, after the batch is moved there (`gpu_augment`).

**Say it like this:** "It chops the epoch into batches and keeps up to eight batch-building jobs in flight in a thread pool, yielding them in order. Disk reads overlap with GPU compute, and I avoid Windows worker processes, which each cost over a gigabyte of RAM."

### Q83. Explain `WindowAttention.forward`, including the relative position bias.

**Answer:**
1. The input has shape (B, nW, N, C): N = 36 tokens per 6×6 window.
2. A single linear layer produces q, k and v, reshaped to (B, nW, heads, N, d).
3. The relative position bias table has (2w−1)² × heads entries. `rel_index` maps every pair of positions in a window to its offset entry.
4. The bias forms an (h, N, N) additive mask. For shifted blocks, the shift mask (nW, N, N) is added too.
5. `F.scaled_dot_product_attention(q, k, v, attn_mask=...)` computes softmax(QKᵀ/√d + bias)·V.
6. The heads are merged and passed through a projection layer.

**Reasoning:** Mention the shapes and why the bias is relative rather than absolute.

**Concept:** *Relative position bias* tells the model how far apart two tokens are (for example, "one to the left"), independent of where they sit in the image. That suits translation-invariant images better than absolute positions.

**Project example:** `self.register_buffer("rel_index", ..., persistent=False)`. It is recomputed in `__init__`, so it is not stored in checkpoints.

**Likely follow-ups:**
- *Why SDPA?* PyTorch can dispatch it to a memory-efficient kernel.
- *What dtype is the mask?* It is cast to q's dtype, so it is bf16 under autocast.

**Say it like this:** "Each window's tokens get queries, keys and values from one linear layer. I add a learned bias that depends only on the relative offset between two positions, plus the shift mask where needed, and let PyTorch's fused attention kernel do the softmax and weighting."

### Q84. What problem does `_shift_mask` solve, and how is it built?

**Answer:** Shifted windows use `torch.roll` to move the feature map by half a window. That lets the next window partition straddle the old window boundaries. But rolling wraps the edges around, so some windows contain tokens from opposite sides of the image that should not attend to each other.

The mask is built like this:
1. Label the map into 9 regions, using three row slices × three column slices.
2. Partition the labels into windows.
3. For each window, compare the labels of every token pair. Pairs with different labels get −1e4 in the additive mask; pairs with the same label get 0.

The result is cached per (H, W, device).

**Reasoning:** First the problem (the wrap-around), then the region trick.

**Concept:** *Cyclic shift + masking* is the efficient implementation of shifted-window attention. It keeps the number of windows the same instead of padding.

**Project example:** `test_shift_mask_blocks_cross_region_attention` checks that the top-left window's mask is all zero and that the bottom-right window has negative entries.

**Likely follow-ups:**
- *Why −1e4 and not −inf?* It stays finite in low precision (bf16), avoids NaN, and still pushes the softmax weight close to zero.
- *Why is the shift undone afterwards?* So features return to their true positions before the residual is added.

**Say it like this:** "Rolling the map makes some windows mix tokens from opposite edges. I label the map into nine regions, and for each window any token pair from different regions gets a large negative bias, so they can't attend to each other. The mask is cached because it only depends on the map size."

### Q85. When does the Swin encoder use shifted windows, and why not on the last stage?

**Answer:** Within each stage, blocks alternate: block 0 uses regular windows, block 1 uses shifted windows (shift = window//2 = 3). The rule is `shift = window // 2 if res > window else 0`. Stage 4's map is 6×6, exactly one window, so shifting would only wrap the map around itself with no new cross-window mixing. That stage has no shift.

**Reasoning:** Shifting only helps when there is more than one window to connect.

**Concept:** The original Swin paper has the same rule: no shift when the feature resolution is at most the window size.

**Project example:** `test_swin_feature_pyramid` asserts that the stage 1 shifts are [0, 3] and the stage 4 shifts are [0, 0].

**Likely follow-ups:**
- *What are the feature sizes?* 48×48 (C=48), 24×24 (96), 12×12 (192), 6×6 (384).
- *How many blocks in total?* 8. Drop-path rises linearly from 0 to 0.1 across them.

**Say it like this:** "Blocks alternate between regular and shifted windows within each stage. The last stage is a single 6 by 6 window, so there's nothing to connect across, and shifting would only scramble it. I disable the shift there, as the original paper does."

### Q86. What does `PatchMerging` do?

**Answer:** It halves the spatial resolution and doubles the channels:
1. Take the four pixels of each 2×2 neighbourhood: `x[:,0::2,0::2]`, `x[:,1::2,0::2]`, `x[:,0::2,1::2]`, `x[:,1::2,1::2]`.
2. Concatenate them along the channel axis to get 4C.
3. Apply LayerNorm, then a Linear layer from 4C to 2C.

This is how the Swin encoder builds its multi-scale pyramid.

**Reasoning:** It is the Transformer equivalent of pooling or a strided convolution.

**Concept:** *Hierarchical feature maps* give coarse, semantic features at low resolution and fine detail at high resolution. A U-Net decoder needs both.

**Project example:** `self.merges` sits between stages in `SwinEncoder`. The dims go 48→96→192→384.

**Likely follow-ups:**
- *Why no bias in the reduce layer?* It follows the original Swin; LayerNorm already provides a shift.
- *Is information lost?* No pixels are thrown away; they are concatenated, then projected to fewer channels.

**Say it like this:** "It's Swin's downsampling: stack each 2×2 group of tokens into the channel dimension, normalise, and project to twice the original channels. Resolution halves, channels double, which gives the pyramid the decoder needs."

### Q87. Explain the gates in `TextSpatialAttention` and the padding mask.

**Answer:**
- **Gates:** two scalar parameters, `gate_attn` and `gate_ff`, both initialised to 0.1. The block adds `tanh(gate) × output` to the residual. At the start, tanh(0.1) ≈ 0.1, so the module only slightly perturbs the visual features. It still gets a gradient from step 0, so it can grow if it helps. tanh also bounds each contribution to ±1× the branch output.
- **Mask:** a boolean `text_mask` (True means valid) becomes an additive bias of −inf at padded tokens. Those tokens get exactly zero attention weight.

**Reasoning:** Explain why the gates start small rather than at zero, and why the mask exists even though there is currently no padding.

**Concept:** *Gated residual injection* (as in Flamingo-style models): a new pathway is added without disrupting an existing one.

**Project example:**
- `test_tsa_attention_properties` checks that attention rows sum to 1, masked tokens get 0 weight, and the SDPA path equals the explicit path.
- The trainer logs `tsa_gates` every epoch.

**Likely follow-ups:**
- *Why not initialise to 0?* At exactly 0, the gradient reaching the branch's own weights would be 0, so the branch couldn't learn until the gate moved.
- *Is there padding in practice?* No. The three prompts are concatenated unpadded, so the mask is all True. It exists for generality.

**Say it like this:** "The attention and MLP outputs are scaled by tanh of a learnable gate that starts at 0.1. The module starts almost as an identity but still learns from the first step. The mask turns padded text tokens into minus infinity, so they get zero attention; tests check that."

### Q88. Why is the soft Dice loss computed over the whole batch instead of per sample?

**Answer:** `soft_dice_loss` sums p·g, p and g over dims (0, 2, 3), meaning batch and pixels together, separately for each region. It then averages over the three regions. Per-sample Dice breaks on slices where a region is absent, which is common for ET: an empty target with an almost-empty prediction gives 0/0 or a meaningless value, and the gradient becomes noisy. With batch Dice, empty samples only add their false-positive mass to the denominator. The smoothing term `s = 1` handles the case where the whole batch is empty.

**Reasoning:** The degenerate case of empty targets is the key point.

**Concept:** *Soft Dice* uses probabilities instead of hard 0/1 predictions, so the loss is differentiable.

**Project example:** `dims = (0, 2, 3)` in `src/losses/dice_focal.py`. `test_dice_focal_values` checks that an empty target with an empty prediction gives a loss of about 0 and no NaN.

**Likely follow-ups:**
- *What is the shape of the returned per-region dice?* (3,) for WT, TC and ET, detached for logging.
- *Why sigmoid inside the loss function?* The model outputs logits; the sigmoid is computed in float32 for stability.

**Say it like this:** "I pool the Dice sums over the whole batch per region rather than per slice. Slices with no ET would otherwise give a 0-over-0 Dice. Pooled, they just contribute their false positives, and smoothing handles a fully empty batch."

### Q89. How is the focal loss computed stably?

**Answer:**
1. Compute the per-pixel BCE with `F.binary_cross_entropy_with_logits(..., reduction="none")`. This is −log p_t, computed stably from the logits.
2. Recover p_t as `exp(-bce)`.
3. The loss is `(1 − p_t)^γ × bce`, with optional α weighting, then averaged.

This never computes `log(sigmoid(z))` directly, which overflows or underflows for extreme logits.

**Reasoning:** Point out the identity p_t = exp(−BCE) and why it avoids numerical problems.

**Concept:** *Log-sum-exp stability.* BCE-with-logits uses a formulation that is safe for any logit value.

**Project example:**
- `test_focal_matches_reference` compares the function against a direct formula on random inputs.
- `test_focal_stable_extreme_logits` uses logits of ±1e4 and asserts the loss and gradients are finite.

**Likely follow-ups:**
- *What does γ do?* It down-weights easy examples. With γ = 2, a pixel at p_t = 0.9 is weighted by 0.01.
- *Why `.float()` first?* So bf16 autocast doesn't reduce the precision inside the loss.

**Say it like this:** "I get the per-pixel cross-entropy from the stable with-logits function, then recover p_t as exp of minus that. The focal factor is one minus p_t, to the power gamma. Nothing ever takes the log of a sigmoid directly, so even logits of ten thousand are fine; there's a test for exactly that."

### Q90. Explain `lr_lambda`.

**Answer:** It returns a function of the step number that multiplies the base learning rate:
- for `step < warmup`: `(step+1)/warmup`, rising linearly to 1;
- after that: `0.5 × (1 + cos(π × min(progress, 1)))`, where `progress = (step − warmup)/(total − warmup)`. This falls from 1 to 0.

`total = steps_per_epoch × epochs = 188 × 40`. `LambdaLR` calls it once per optimiser step.

**Reasoning:** Explain the formula, and that the scheduler steps per optimiser step, not per epoch.

**Concept:** A *learning-rate schedule* changes the step size over training. Large steps early help exploration; small steps late help fine-tuning.

**Project example:** `self.sched.step()` sits inside the `(i + 1) % grad_accum == 0` block. The scheduler state is saved in `last.pt`, so the schedule continues correctly after a resume.

**Likely follow-ups:**
- *What happens with early stopping?* The run ends before the learning rate reaches 0.
- *Why `max(1, total − warmup)`?* It prevents division by zero.

**Say it like this:** "The multiplier goes up linearly over the first 200 steps, then follows half a cosine from one down to zero over the planned 40 epochs. It's stepped per optimiser update, and its state is checkpointed, so resuming doesn't restart the schedule."

### Q91. How does `_save` make checkpointing safe against crashes?

**Answer:** It writes the full state to `last.pt.tmp` first, then calls `tmp.replace(last.pt)`. `replace` is atomic on the same filesystem. If the process is killed mid-write, the old `last.pt` stays intact. You never end up with a half-written, corrupt checkpoint. `best.pt` is written only when the validation metric improves, and it holds just the weights, config, epoch and metric.

**Reasoning:** Explain the failure mode it protects against.

**Concept:** *Atomic rename*: write to a temporary file, then rename it over the target. Readers see either the old file or the new one, never a partial one.

**Project example:** `Trainer._save` in `src/training/trainer.py`. This mattered because training processes were killed several times under memory pressure and resumed cleanly.

**Likely follow-ups:**
- *Is `best.pt` atomic too?* No. It is written directly; making it atomic as well would be a small improvement. [[PROPOSED]]
- *Is a checkpoint saved every epoch?* Yes, `last.pt` always.

**Say it like this:** "I write the checkpoint to a temp file and then atomically rename it over `last.pt`. A crash in the middle of saving leaves the previous good checkpoint. That wasn't theoretical; training was killed several times and resumed without losing more than an epoch."

### Q92. What exactly does `_maybe_resume` restore, and why the RNG states?

**Answer:** If `last.pt` exists, it restores:
- the model, optimiser and scheduler state dicts;
- `start_epoch = epoch + 1`;
- the best metric, `bad_epochs` and the history;
- the Python, NumPy, torch and CUDA RNG states;
- the dataset's own `numpy.Generator` state.

Restoring the RNG states makes the resumed run draw the same slice samples and augmentations it would have drawn if it had never stopped.

**Reasoning:** Resuming with just the weights isn't enough. The optimiser momentum, the learning-rate position, early-stopping progress and randomness all matter.

**Concept:** *Exact resumability* means a run interrupted and resumed should behave like an uninterrupted run (up to GPU non-determinism).

**Project example:**
- `"ds": self.train_ds.rng.bit_generator.state` in `_state`.
- `random.setstate(...)`, `np.random.set_state(...)`, `torch.set_rng_state(...)`.
- E5 resumed from 5 completed epochs after a crash.

**Likely follow-ups:**
- *Is it perfectly deterministic?* Not on the GPU: cuDNN and atomics can vary. It is close enough.
- *What about the early-stopping counter?* Restored, so patience carries over correctly.

**Say it like this:** "Resuming restores everything: weights, optimiser momentum, learning-rate position, the early-stopping counter and history, plus every random number generator, including the dataset's sampler. So it picks up the same sampling sequence rather than starting a different random run."
