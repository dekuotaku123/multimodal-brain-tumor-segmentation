## Answer Key

Check each answer against what you wrote. A full-marks answer contains the key facts **and** the "why". Where a file is named, open it after marking to confirm the detail with your own eyes.

### Section A answers

**A1.** Input: four co-registered, skull-stripped 3D brain MRI volumes of one patient (T1, T1ce, T2, FLAIR), normally 240 × 240 × 155 voxels at 1 mm. Output: a 3D segmentation that labels every voxel as background or as one of three nested tumour regions (WT, TC, ET). Around it come measurements, a report, 2D and 3D views, and a downloadable NIfTI label file.
*Why it matters:* every later answer builds on this input/output contract.

**A2.**
- **T1:** baseline anatomy (grey and white matter structure).
- **T1ce** (T1 after contrast injection): areas where contrast leaks through a damaged blood–brain barrier appear bright. This is how *enhancing tumour* is seen.
- **T2:** fluid and oedema appear bright.
- **FLAIR:** like T2 but with the fluid in the brain's ventricles suppressed. Oedema around the tumour stands out, so it is the best modality for the *whole tumour* extent.

*Why four:* each region is defined by a different contrast, so no single scan shows everything. This is the reason the project is "multimodal".

**A3.**
- **WT** (whole tumour) = labels {1, 2, 4}: necrotic/non-enhancing core plus oedema plus enhancing tumour.
- **TC** (tumour core) = {1, 4}.
- **ET** (enhancing tumour) = {4}.

They are nested: ET ⊆ TC ⊆ WT. File: `src/data/labels.py`, `brats_to_regions`.

**A4.** MSD → BraTS: 0 → 0, 1 (oedema) → 2, 2 (non-enhancing tumour) → 1, 3 (enhancing tumour) → 4. The function is `msd_to_brats` in `src/data/labels.py`. It uses a lookup table and raises `ValueError` if it sees a label outside {0, 1, 2, 3}.
*Why:* the code works internally in the BraTS convention so that it matches the standard evaluation regions and official BraTS files.

**A5.** The three regions **overlap**: an ET voxel is also TC and also WT. Softmax forces exactly one class per voxel, with probabilities summing to 1, so it suits mutually exclusive classes. Three independent sigmoids give three yes/no answers per voxel ("is this WT?", "is this TC?", "is this ET?"), which matches overlapping regions directly. It also means the loss can be computed per region.

**A6.** 484 labelled patients, split by patient into 339 train, 73 validation and 72 test (ratios 70/15/15), with seed 42. File: `configs/split.json`, created by `patient_split` in `src/data/split.py`.

**A7.** Neighbouring slices of the same patient are almost identical. If slices from one patient were in both training and test, the model would be tested on images it had effectively already seen. The test score would then be inflated: this is called *leakage*. Splitting by patient keeps every test patient completely unseen.
`assert_disjoint` (in `src/data/split.py`) raises `AssertionError("Patient leakage between splits")` if any patient ID appears in two sets. `load_split` calls it every time the split is loaded, so the check runs at train and evaluation time, not just once.

**A8.** Brain mask = every voxel where **any** of the four modalities is non-zero (`brain |= v != 0` in `preprocess_case`). It works because BraTS/MSD data are skull-stripped and the background is set to exactly 0. If the mask has fewer than 1000 voxels, a `ValidationError` is raised: the input is probably not skull-stripped brain MRI.

**A9.** For each modality separately:
1. Take only the brain-mask voxels.
2. Compute their mean μ and standard deviation σ (σ is replaced by 1 if it is below 1e-6).
3. Transform every voxel to z = (v − μ)/σ.
4. Clip to [−5, 5].
5. Set the background to 0.

Function: `normalize` in `src/data/preprocess.py`.
*Why brain-only:* including the huge zero background would distort μ and σ. *Why clip:* a few extreme bright voxels would otherwise dominate. *Why per modality:* MRI intensities have arbitrary units that differ between scanners and sequences.

**A10.** 192² / 240² = 36,864 / 57,600 = 0.64, so the crop removes **36%** of the in-plane pixels. The crop window is centred on the brain mask's bounding box: `_crop_offset` takes the centre of the box, subtracts 96, and clamps the result so the window stays inside the image. Only axial slices containing brain are kept (`z_min` to `z_max`). `prepare_data.py` checked every case: 0 tumour voxels were lost on all 484 cases.

**A11.** `uncrop(pred_crop, meta)` in `src/data/preprocess.py`. It creates an empty array of the original shape (`orig_shape`) and writes the cropped prediction at the stored offsets `y0`, `x0` (in-plane) and `z_min` (first kept axial slice). These offsets are saved in the `CaseMeta` dataclass during preprocessing. Everything outside the crop is filled with 0.

**A12.** "2.5D" means the model is a 2D network (it predicts one slice at a time), but its input includes the neighbouring slices, so it gets some 3D context. With `context: 1` it sees slices z−1, z and z+1 of each modality. Channels = 4 × (2 × context + 1) = 4 × 3 = **12**. This is computed in `build_model` (`in_ch = 4 * (2 * cfg["data"]["context"] + 1)`). The output is the 3 region maps of the centre slice only.

**A13.** It **clamps** the indices with `np.clip(..., 0, Zk - 1)`, so at z = 0 the "previous" slice is slice 0 again (the edge slice is replicated). `test_context_stack_edges` in `tests/test_data.py` checks exactly this.

**A14.** A 4 × 4 convolution with stride 4 maps 192 → 192/4 = 48 in each direction and 12 → 48 channels. Shape: (B, 48, 48, 48), stored as (batch, H, W, C) after the permute in `PatchEmbed`, followed by LayerNorm. That is 48 × 48 = 2304 tokens of 48 dimensions each.

**A15.** Output: **(B, 24, 24, 96)**. Inside `PatchMerging`:
1. Take the four interleaved sub-grids `x[:, 0::2, 0::2]`, `x[:, 1::2, 0::2]`, `x[:, 0::2, 1::2]`, `x[:, 1::2, 1::2]`.
2. Concatenate them on the channel axis: (B, 24, 24, 192), i.e. 4C.
3. Apply LayerNorm.
4. Apply a Linear layer from 4C to 2C = 96.

Resolution halves and channels double, like pooling plus a channel increase in a CNN.

**A16.** Window 6 × 6 = **36 tokens per window**.

| Stage | Map size | Windows |
|---|---|---|
| 1 | 48 × 48 | (48/6)² = 64 |
| 2 | 24 × 24 | (24/6)² = 16 |
| 3 | 12 × 12 | (12/6)² = 4 |
| 4 | 6 × 6 | 1 |

`SwinEncoder` raises an error if any stage resolution is not divisible by the window. That is why window 6 was chosen: 48, 24, 12 and 6 are all divisible by 6, but not by 7.

**A17.** At 6 × 6 a single window already covers the whole map, so every token already attends to every other token. Shifting would add nothing, and would only wrap tokens around. In `SwinEncoder.__init__`: `shift = window // 2 if res > window else 0`. `test_swin_feature_pyramid` asserts that stage 1 blocks have shifts [0, 3] and stage 4 blocks have [0, 0].

**A18.** Plain window attention never lets tokens in neighbouring windows exchange information. Shifting the map by 3 pixels (`torch.roll`) makes new windows that straddle the old borders. But rolling wraps the bottom/right edge around to the top/left, so some windows then contain pixels that are not neighbours in the real image.
`_shift_mask` labels the regions that came from different places. It adds −10,000 to the attention score between tokens from different regions, so after softmax their attention weight is effectively 0. `test_shift_mask_blocks_cross_region_attention` checks that the top-left window has no masked pairs and the bottom-right window does.

**A19.** A learned table of biases added to the attention scores. The bias depends only on the *relative* offset (dy, dx) between two tokens inside a window, so the model can learn "tokens 1 pixel apart should attend more" no matter where the window is. Offsets range from −5 to +5 in each direction, which is 11 values per axis, so the table has (2·6 − 1)² = **121 rows**, one column per attention head. `rel_index` maps each token pair to its row. File: `WindowAttention` in `src/models/swin.py`.

**A20.** The Swin encoder's first features are already at 1/4 resolution (48 × 48). The decoder needs fine, full-resolution detail to draw precise boundaries. `stem0` gives skip features at 192 × 192 (24 channels) and `stem1` at 96 × 96 (32 channels). The last two decoder stages (`up1`, `up0`) concatenate these. Without them, the decoder would have to invent detail at 96 and 192 resolution from 48 × 48 features, and boundaries would become blocky.

**A21.** `UpBlock(cin, cskip, cout)` in `src/models/blocks.py`:
1. A transposed convolution (kernel 2, stride 2) doubles height and width and changes channels to `cout`.
2. The matching encoder skip feature map is concatenated on the channel axis (`cout + cskip` channels).
3. A `ConvBlock` refines the result: two 3 × 3 convs with InstanceNorm and LeakyReLU, plus a residual connection.

So upsampled "what" information (coarse features) is combined with "where" information (fine skip features).

**A22.** DropPath randomly skips a whole residual branch for some samples during training: the branch output is multiplied by 0 or by 1/(1−p). This regularises deep networks, which then rely less on any single block. The rate increases linearly from 0 to 0.1 over the 8 blocks (`torch.linspace(0, drop_path, sum(depths))`), so deeper blocks are dropped more often. It is **off at inference**: `if not self.training ... return x`.

**A23.**

| Model | Parameters |
|---|---|
| U-Net (E1) | 8.117 M |
| Swin-UNet (E2/E3) | 7.013 M, of which the encoder is 5.130 M |
| Swin-UNet + text TSA (E4) | 8.938 M |
| Swin-UNet + learned-token TSA (E5) | 9.013 M |

The smallest is the Swin-UNet. *Why it matters:* the Swin-UNet's results are not explained by "it simply had more parameters".

**A24.** With p = sigmoid(logits), g = target, s = 1:

```text
Dice_r = (2 * sum(p * g) + s) / (sum(p) + sum(g) + s)
loss   = mean over the 3 regions of (1 - Dice_r)
```

The sums run over dims (0, 2, 3): batch, height and width together, separately for each region (dim 1). It is "batch Dice" because all slices in the batch are pooled into one overlap score per region instead of one per slice. Many slices have no ET or TC. A per-slice Dice on such a slice is 0/0-like and unstable; pooling avoids that.

**A25.** If the target and the prediction are both empty for a region in the whole batch, the formula would be 0/0. With s = 1 it becomes 1/1 = 1, so the loss is 0: there is no penalty for correctly predicting "nothing". Smoothing also keeps the gradient finite. `test_dice_focal_values` checks that an empty target with an empty prediction gives a loss near 0, with no NaN.

**A26.** FL = −(1 − p_t)^γ · log(p_t), where p_t = p if the target is 1, else 1 − p. The factor (1 − p_t)^γ with γ = 2 shrinks the loss of easy pixels: a background pixel predicted with p_t = 0.99 is multiplied by 0.0001. Most of the gradient therefore comes from hard pixels, which are mostly tumour boundaries and rare tumour pixels.
The code computes `bce = BCE_with_logits(...)` (equal to −log p_t, computed stably) and `p_t = exp(−bce)`. Computing `log(sigmoid(z))` directly overflows or becomes `log(0) = −inf` for very large logits. `test_focal_stable_extreme_logits` uses ±10,000 and checks that the loss and gradients stay finite.

**A27.** Dice + BCE: E1 (U-Net) and E2 (Swin-UNet). Dice + Focal: E3, E4 and E5. Configs: `configs/e*.yaml`; implementation: `build_loss`.

**A28.**
- Effective batch = 16 × 2 = **32**.
- Scheduler steps per epoch = ceil(6000 / 32) = ceil(187.5) = **188**.
- Total = 188 × 40 = **7,520** steps.
- The warmup of 200 steps is therefore about 1 epoch.

Bonus detail: the threaded loader drops the last incomplete batch, giving 6000/16 = 375 batches. That is 187 full accumulation pairs, so the real number of optimizer steps per epoch is 187, one fewer than the scheduler assumes. The cosine therefore ends a fraction short of zero. This is harmless but worth knowing.

**A29.** 6000 × 0.6 = **3,600** slices with tumour and 2,400 without, re-drawn every epoch (`SliceDataset.resample`). Most axial slices of a brain contain no tumour. Uniform sampling would show the model mostly empty slices, so it would learn slowly about tumours and could drift towards predicting "nothing". Keeping 40% empty slices still teaches it not to produce false positives.

**A30.** AdamW, lr 3e-4, weight decay 1e-4. Linear warmup over 200 steps, then cosine decay from the base rate towards 0 over the remaining scheduled steps (`lr_lambda` in `src/training/trainer.py`). Gradients are clipped to norm 1.0 before every optimizer step.

**A31.** Autocast runs the forward pass in 16-bit **bfloat16** where it is safe (matrix multiplications, convolutions) and keeps sensitive operations in fp32. This makes training faster and lowers memory use. bf16 has the same exponent range as fp32, so very small gradients do not underflow, and no `GradScaler` is needed. fp16 has a narrower range and normally requires loss scaling. The losses also convert logits to `.float()` before computing.

**A32.** Stop when the validation mean Dice has not improved for **8 consecutive epochs** (patience 8), or after 40 epochs. The metric is the per-patient 3D Dice, averaged over WT, TC and ET, on a fixed random subset of **25 validation patients** (`val_cases: 25`, chosen once with seed 42). It is computed on the cropped cache volumes for speed (`validate_cases`).

**A33.** `last.pt` contains:
- model weights;
- optimizer state (AdamW's running averages);
- scheduler state;
- epoch, best metric, early-stopping counter (`bad_epochs`) and history;
- config;
- every random-number-generator state: Python, NumPy, torch CPU, CUDA, and the dataset sampler's generator.

`best.pt` keeps only the model weights, config, epoch and best metric. The extra state lets an interrupted run continue *exactly* as if it had never stopped: same learning rate, same optimiser momentum, same patience count, same random draws. Weights alone would restart the schedule and the momentum.

**A34.** It is an **atomic write**. If the process is killed while `torch.save` is writing, only the `.tmp` file is half-written and the previous `last.pt` stays intact. `Path.replace` swaps the files in one filesystem operation, so a usable checkpoint always exists. This mattered because training processes really were killed several times by low memory.

**A35.**
- Dice = 2TP / (2TP + FP + FN) = 160 / 200 = **0.80**.
- IoU = TP / (TP + FP + FN) = 80 / 120 = **0.667**.
- Precision = TP / (TP + FP) = 80 / 100 = **0.80**.
- Recall = TP / (TP + FN) = 80 / 100 = **0.80**.
- General conversion: IoU = Dice / (2 − Dice). Check: 0.8 / 1.2 = 0.667.

**A36.**
- (a) Both empty: Dice = IoU = 1, HD95 = 0. The model correctly found nothing.
- (b) Exactly one empty: Dice = IoU = 0, HD95 = **373.13 mm**.

373.13 mm is the diagonal of the 240 × 240 × 155 mm volume, √(240² + 240² + 155²) = √139,225 ≈ 373.13 (`HD_MAX` in `src/evaluation/metrics.py`). This BraTS convention is why the mean ET HD95 is around 19–26 mm while the median is about 2.4 mm.

**A37.** HD95 measures how far apart the *boundaries* of two masks are, in millimetres. For every surface voxel of the prediction, find the distance to the nearest surface voxel of the ground truth, and vice versa. Pool all those distances and take the 95th percentile.
Surfaces are computed as `mask XOR erosion(mask)` with 6-connectivity (`_surface`), and distances use `distance_transform_edt` with the voxel spacing. The 95th percentile ignores the worst 5% of points, so one stray voxel far away does not dominate the score the way it would with the maximum (classic Hausdorff distance).

**A38.**
- **Macro:** compute Dice for each patient, then average across patients. Each patient counts equally.
- **Micro:** add up TP, FP and FN over all patients, then compute one Dice. Large tumours dominate.

The headline numbers are **macro** means. Micro Dice is also reported in `comparison_test.md`. Macro is the BraTS convention and reflects performance on typical patients, including small tumours.

**A39.** Specificity = TN / (TN + FP). TN counts all correctly-labelled background voxels in the full 240 × 240 × 155 grid, almost 9 million voxels, while the errors are a few thousand voxels. Any model that does not wildly over-segment gets about 0.999. The metric therefore cannot separate good models from mediocre ones here. It is reported for completeness, but Dice, IoU, precision, recall and HD95 carry the information.

**A40.** Test mean Dice:

| Experiment | Mean Dice |
|---|---|
| E1 | 0.813 |
| E2 | 0.815 |
| E3 | 0.822 |
| E4 | 0.807 |
| E5 | 0.823 |

Deployed E3: WT 0.903, TC 0.813, ET 0.750.

**A41.** Probability > 0.5 per region. It was fixed in advance and not tuned on validation or test data. The only post-processing is **hierarchy enforcement**: `regions_to_brats` turns the three thresholded masks into one label map (ET → 4 first priority, then TC → 1, then WT → 2), and `brats_to_regions` converts it back into nested masks. Effectively, TC becomes TC ∪ ET and WT becomes WT ∪ TC ∪ ET. Both functions are in `src/data/labels.py` and are called from `Predictor.predict`.

**A42.** Voxel volume = 1 × 1 × 1 mm = 1 mm³ = 0.001 mL, because 1 mL = 1 cm³ = 1000 mm³. So 117,480 × 0.001 = **117.48 mL**, shown as 117.5 mL (`region_stats`: `vox_ml = prod(spacing) / 1000`).

**A43.**
- **Contains** (any four): region volumes in mL and voxel counts; proportions such as TC/WT and ET/WT; axial slice range and the slice with the largest cross-section; bounding-box extent in mm; number of connected components and the largest component's share; mean probability inside each region; the image-geometry side of the centroid relative to the brain-mask midline; ground-truth metrics if a label was supplied; a disclaimer; a confidence note.
- **Never contains:** diagnosis, tumour type or grade, prognosis, treatment advice, symptoms or patient history.

`test_report_grounded` in `tests/test_metrics_report.py` fails if the findings contain "glioma", "grade", "diagnos", "prognos", "treatment" or "symptom". It also checks that the disclaimer says "not a medical diagnosis".

**A44.** FastAPI runs `async def` endpoints on a single event loop thread. Loading NIfTI files and running the model are slow, *blocking* operations: CPU/GPU work that never yields. If they ran directly inside the async function, the event loop would freeze and no other request could be served, not even `/health`. `run_in_threadpool` moves the blocking call to a worker thread and lets the event loop keep serving while it `await`s the result.

**A45.** Checks happen per file, in order:
0. Before any file is read, `/predict` checks that either all four modalities or exactly one `image4d` was given. Otherwise it returns **422**.
1. The filename must end with `.nii` or `.nii.gz`. Otherwise **400**.
2. The file is streamed to disk in 1 MiB chunks. If it exceeds `MAX_UPLOAD_MB`, the response is **413**.
3. For `.nii.gz`, the first two bytes must be the gzip magic bytes `1f 8b`. Otherwise **400** "not a gzip file". A corrupt gzip stream also gives **400**.
4. The first four (decompressed) bytes must equal 348 or 540, the NIfTI-1/NIfTI-2 header size, in either byte order. Otherwise **400** "not a valid NIfTI file".

Later, validation errors from loading or preprocessing give **422**, and other read errors give 400.

**A46.** `valid_id` checks that a prediction ID is exactly 32 characters and that every character is a lowercase hex digit 0–9 or a–f. IDs are used to build file paths (`results_dir / pid`). Without the check, a crafted ID such as `../../etc` could make the server read files outside the results folder. This attack is called **path traversal**. `test_unknown_and_malformed_ids` sends such IDs and expects 404.

**A47.** After each prediction, `_prune` lists the result folders, sorts them by modification time, and deletes all but the newest `MAX_RESULTS`, so disk use stays bounded. The default is **50** (`MAX_RESULTS` environment variable, `backend/app/config.py`).

**A48.** The browser requests `/results/{id}/slice/pred/{axis}/{index}.png`. The server takes that slice of `pred.npy`, rotates it with `rot90` for display orientation, and encodes it as an 8-bit greyscale PNG. The pixel value *is* the BraTS label: 0, 1, 2 or 4.
In the browser, `colorize` draws the PNG to an off-screen canvas and reads the pixels. For each pixel it picks a colour: yellow if WT is visible and the value is 1, 2 or 4; then red if TC is visible and the value is 1 or 4; then blue if ET is visible and the value is 4. Later rules overwrite earlier ones, so inner regions are drawn on top. Alpha is set from the opacity slider, and pixels with no colour become transparent. The result is drawn over the greyscale MRI slice on the visible canvas.

**A49.**
- The **frontend** container (nginx 1.27) serves the built React files on port 80, published to the host as `FRONTEND_PORT` (default 8080).
- A request to `/api/health` matches nginx's `location /api/`, which proxies it to `http://backend:8000/`. The trailing slash strips `/api`, so the backend receives `/health`. `backend` resolves through Docker's internal network.
- Host mounts into the backend container:
  - `MODEL_DIR` → `/models`, **read-only**;
  - `SAMPLES_HOST_DIR` → `/data/samples`, **read-only**.
- Results go to a named Docker volume, `results`, mounted at `/data/results`.

**A50.** **48** tests (`python -m pytest -q tests`). Examples, one per file:
- `test_data.py`: `test_patient_split_disjoint_and_reproducible` protects against leakage and an unreproducible split.
- `test_models.py`: `test_gradient_flow` protects against parameters that never learn, e.g. a disconnected TSA module.
- `test_metrics_report.py`: `test_hd95_shift` protects against wrong distance units or spacing handling.
- `test_api.py`: `test_upload_limit` protects against unbounded uploads filling the disk.

They run without the dataset because `tests/conftest.py` builds small synthetic "phantoms": ellipsoid brains with spherical tumour labels. The API tests build a tiny randomly-initialised U-Net checkpoint. These phantoms test the code's mechanics only and are never used as patient data.

### Section B answers

**B1.** A 2.5D model gives some through-plane context (it sees z−1, z, z+1) at nearly the cost of a 2D network.

| Option | Advantage | Cost |
|---|---|---|
| Pure 2D | Simplest, cheapest | Cannot tell whether a bright spot continues into adjacent slices |
| Full 3D | Full 3D context | Much more GPU memory per sample (a 3D patch of 128³ × 4 channels with 3D attention would not fit on the 6 GB laptop GPU at a useful batch size) and many fewer training samples per epoch |
| 2.5D (chosen) | Small (12 × 192 × 192 inputs), fast, thousands of training slices per epoch, about 1.1 GB peak memory at batch 16 | Context is limited to ±1 slice, and slices are predicted independently, so 3D consistency between slices is not guaranteed |

**B2.** Convolutions are excellent at local texture and edges, and work well with little data. Transformers (self-attention) can relate distant parts of the image, which helps with large or irregular tumours and oedema. The hybrid uses Swin attention for the multi-scale encoder, plus convolutional stems for full- and half-resolution detail, and a convolutional U-Net decoder for precise boundaries. A pure Transformer would lose fine detail below its 4 × 4 patch size and needs more data. A pure CNN is the baseline (E1), which the project compares against.

**B3.**
- **Embedding 48 instead of 96:** half the width keeps the total near the U-Net's size (7.0 M vs 8.1 M), for a fair comparison and to fit the laptop GPU and roughly hour-long training budget.
- **Depths 2-2-2-2 instead of 2-2-6-2:** fewer blocks for the same reasons. Stage 3 operates on only 12 × 12 here, so six blocks there would add cost for little gain on 192 × 192 input.
- **Window 6 instead of 7:** 192/4 = 48, and the stage resolutions 48, 24, 12 and 6 must all be divisible by the window. 7 divides none of them.
- **No ImageNet pretraining:** the input has 12 MRI channels, not 3 RGB channels, and different statistics, so ImageNet weights do not map directly. Training from scratch keeps the comparison with the from-scratch U-Net clean.

All reductions are documented in `docs/ARCHITECTURE.md`.

**B4.**
- **Benefits:** full control. The 12-channel input, the custom stage resolutions, returning every stage's features for the decoder, and the `scaled_dot_product_attention` kernel with the bias passed as a mask all became simple. It also proves understanding: shift masks, relative position bias and patch merging are all visible and unit-tested.
- **Costs:** more code to maintain, more risk of subtle bugs (mitigated by tests such as the window round trip, feature-pyramid shapes and the shift mask), no ready pretrained weights, and fewer battle-tested optimisations than `timm` or MONAI.

For a product, a maintained library would usually win. For a learning and research project, from scratch was a reasonable choice.

**B5.** It prevents **training/serving skew**: the model seeing differently prepared data in production than in training, for example a different normalisation or crop. Skew silently destroys accuracy without raising any error. `prepare_data.py` (training cache), `evaluate.py` and `Predictor` (API) all call the same `preprocess_case` and `uncrop`, so the two paths are identical by construction.

**B6.** Model selection must not use the test set. Otherwise the test score is no longer an unbiased estimate: you would be picking the model that got luckiest on those 72 patients. The project chose by **full-validation-split mean Dice**: E3 0.826 versus E5 0.816. On test, E3 vs E5 is −0.001 with a 95% CI of [−0.011, +0.007], a tie. E3 is also simpler: no attention module and no extra 98 × 768 tokens. Choosing E3 is the methodologically correct decision.

**B7.** A control experiment changes exactly one factor, so an effect can be attributed to that factor. E4 adds two things to E3: (1) extra cross-attention capacity, and (2) text-derived content in the keys and values. E5 keeps (1) and removes (2), using learned tokens of identical shape.
- E4 vs E3 mixes both effects.
- E4 vs E5 isolates the effect of the **text content** alone.

E5 beat E4 significantly (+0.015), which shows the text content itself did not help.

**B8.** The two models are tested on the **same 72 patients**, and some patients are hard for every model. A paired bootstrap resamples patients and recomputes the *difference* for each resample, so the shared patient difficulty cancels and the confidence interval reflects only the models' disagreement. Two independent means would be much noisier.
More conclusive evidence would need: more test patients (e.g. an external set such as BraTS 2021), several training seeds per model (to measure training noise, which the bootstrap does not capture), and possibly cross-validation.

**B9.** The data are large binary arrays (volumes of millions of voxels, NIfTI files, PNGs and meshes). Each result is written once and read many times, nothing is shared between users, and there is no relational query to run. A folder per prediction, named by a random UUID, is simple, needs no extra service, works on any Docker host, and `_prune` bounds its size.
A database becomes the better choice once you need user accounts, sharing and permissions, searching or listing past predictions, audit trails, multiple backend servers that must see the same metadata, or retention policies. Then you would keep metadata in a database (e.g. PostgreSQL) and the large arrays in object storage (e.g. S3).

**B10.** The model and GPU are shared by all requests. Two inferences at once could exhaust the GPU's memory or slow both down unpredictably. The lock (`threading.Lock`, "one GPU inference at a time") makes predictions run one after another, while other endpoints (slices, reports, health) keep working.
Trade-off: throughput is capped at one volume at a time, so if five users submit together, the fifth waits for the four before it. That is acceptable for a demo. At scale you would use a job queue, several GPU workers and request batching.

**B11.**
- **Why one worker:** each uvicorn worker is a separate process that loads its own copy of the model and PyTorch, so memory multiplies, and the in-process lock only protects inside one process. With one worker, the lock really serialises GPU/CPU inference, memory stays predictable on a small host, and `_prune` runs with no cross-process races.
- **With four workers:** about four times the RAM, up to four simultaneous inferences competing for the same CPU/GPU, and a lock that no longer guarantees one-at-a-time. More concurrency is better done with a queue and dedicated inference workers.

**B12.** A volume is 240 × 240 × 155 × 4 modalities, about 36 million values. Sending it all would mean a large download before the viewer could show anything, and the browser would need NIfTI parsing and windowing code. Rendering on the server sends only the slice being looked at: a 240 × 240 PNG of a few kilobytes, cached by the browser (`Cache-Control: max-age=3600`). Images appear quickly and the frontend stays simple.
Trade-off: scrolling quickly causes many small requests, and the viewer needs the server to stay online. A larger product might stream the volume once and render it with WebGL.

**B13.** The raw labels let the browser recolour instantly when the user toggles WT/TC/ET or moves the opacity slider, with no new server request. One label PNG supports every colour combination. A pre-coloured overlay would need a server round-trip for every toggle, or several pre-rendered variants per slice.

**B14.**

| Approach | Advantage | Disadvantage |
|---|---|---|
| Lazy + cached (chosen) | Prediction returns sooner; meshes are only computed for users who open the 3D tab; the ground-truth mesh is only built if requested | The first 3D view waits for marching cubes |
| Inside `service.run` | First 3D view is instant | Every prediction pays the mesh cost, even if nobody looks at 3D, which increases the main latency users care about |

Caching (`mesh_pred.json`) makes the second and later views fast either way.

**B15.**
- **CPU image:** works on any Docker host without NVIDIA drivers or the CUDA toolkit. The image is much smaller (no CUDA wheels). Inference is about 11 s per volume on CPU, acceptable for a demo. The README documents how to build a GPU variant.
- **Read-only mount:** the image contains only code. The same image can serve different model versions just by changing `MODEL_DIR`, and rebuilding is not needed when weights change. Weights stay out of image registries, where licensing or size might be an issue. Read-only means a bug or attack in the app cannot modify the model file.

**B16.** The aim was a clean, honest comparison between architectures and losses. Tuning the threshold, filtering components or ensembling would add choices that could be (accidentally) tuned towards the test set, and would mix post-processing gains into the comparison. Every experiment uses the identical, untuned protocol, so the differences between E1–E5 come from the models themselves. These tricks are listed as future work. The prediction code already has a `tta_flip` option, but it is not used.

**B17.** Every sentence in the report is produced by template code from numbers measured on the masks: voxel counts, spacing, bounding boxes, connected components. The report cannot state anything that is not in the data. Clinical words are excluded and tested for, the disclaimer is always attached, and side-of-midline statements are explicitly labelled as image geometry.
Trade-off: the text is rigid and less fluent than a language-model report, and it cannot describe appearance or give context. But it cannot hallucinate, which matters far more in a medical setting.

**B18.** On Windows, PyTorch `DataLoader` workers are separate processes started with "spawn". Each re-imports torch and the project, costing about 1.7 GB of RAM per worker, and they were respawned per epoch before persistent workers were used. On a 16 GB machine this led to memory pressure and training processes being killed.
`ThreadedBatchLoader` builds batches in threads inside the same process, using file reads that release Python's GIL, and moves augmentation (flips, intensity scale/shift) to the GPU in `gpu_augment`. The result was about 2.5× faster epochs and flat memory.
Trade-off: threads share the GIL, so CPU-heavy Python augmentation would not parallelise well. That is why augmentation moved to the GPU. Also, two training pipelines exist: E1 and E3 used the CPU path, E2, E4 and E5 the GPU path, with the same transforms and parameter ranges.

**B19.** `np.memmap` maps the whole file into the process's address space. On Windows, pages it touches are counted in the process's working set, so over a long random-access run the process appeared to use around 10 GB, and low-memory conditions killed it.
`seek` + `read` opens the file, jumps to the byte offset of the needed slices (computed from the `.npy` header), and reads just those bytes into a new buffer. The OS file cache still speeds up repeated reads, but those pages are not charged to the process. Memory stayed flat. `test_seek_read_matches_full_load` proves the bytes returned are identical to a full `np.load`.

**B20.** A reasonable priority order:
1. **Asynchronous job queue + dedicated GPU workers.** Requests currently block for the whole inference and are serialised by one lock. Accept the upload, return a job ID immediately (HTTP 202), and let a pool of GPU workers pull jobs, possibly batching them. This changes the request-handling model, so it comes first.
2. **Object storage + metadata database.** Local folders do not work across many servers. Put arrays and files in S3-like storage with lifecycle rules, and keep job and result metadata in PostgreSQL.
3. **Authentication, authorisation and multi-tenancy.** Hospitals' data must be isolated and access audited. This is mandatory once real patient data are involved.
4. **Model serving optimisation and autoscaling.** Export to ONNX/TensorRT, run under a serving system such as Triton or TorchServe, and autoscale workers on queue length.
5. **Observability and validation.** Metrics, tracing, alerting, input-distribution monitoring, model versioning and an external clinical validation study.

The order goes from correctness under load, to state, to security, to cost, to operations. Regulatory approval would sit outside pure engineering.

### Section C answers

**C1.** *Hypothesis:* the model checkpoint was not found or could not be loaded. `InferenceService.load` catches the exception, stores it in `load_error`, and keeps the API running in "degraded" mode on purpose.
*Check:*
1. Read `model_error`: `FileNotFoundError` means a wrong path.
2. Check the `MODEL_CHECKPOINT` environment variable. By default it is `artifacts/checkpoints/deploy/model.pt` relative to the repository root.
3. Confirm the file exists (`dir artifacts\checkpoints\deploy`).
4. In Docker, check that `MODEL_DIR` in `.env` points at the folder containing `model.pt`.

*Fix:* point the variable at the right file. Or recreate the file with `python scripts/export_model.py <best.pt>`, if you have a training checkpoint. Then restart the server; the model is loaded once at startup in `lifespan`. `/predict` meanwhile returns 503 "Model not loaded".

**C2.** *Hypothesis:* the browser is not reaching FastAPI through the proxy. That message comes from `api.ts` when `fetch` itself fails.
*Check:*
1. Open `http://localhost:8000/health` directly. If that fails, the backend is not running or is on another port.
2. If you started the backend on a different port (e.g. 8001), the Vite proxy still targets 8000. Start Vite with `VITE_PROXY_TARGET=http://localhost:8001` set in the environment.
3. Confirm you opened the Vite URL (`http://localhost:5173`) and not the `index.html` file directly; only the dev server provides the `/api` proxy.
4. In Docker, check `docker compose ps` and the backend logs.

*Fix:* run the backend on the port the proxy expects, or set the proxy target, then reload the page.

**C3.** *Hypothesis:* the files are not on the same voxel grid. They might come from different registration steps, or have been resaved with different headers, so the 4 × 4 affine matrices differ by more than 1e-3. A viewer that displays each file separately will not show this.
*Check:* load each file with `nibabel` and print `img.affine` and `img.shape`. Compare the T2 affine with the T1 affine.
*Fix:* co-register the modalities to one reference (the BraTS pipeline registers to SRI24 and skull-strips), and save them with identical affines. Do **not** just copy the header across if the images were not actually registered, because the model would then see misaligned anatomy. This check is deliberate: `load_separate_modalities` refuses rather than silently producing wrong segmentations.

**C4.** Not necessarily broken. Under the BraTS convention, if the ground truth has **no** enhancing tumour but the model predicts even a few ET voxels, or the reverse, that patient gets ET Dice 0 and HD95 373.13 mm.
*Check:* look at `gt_voxels` and `pred_voxels` for ET in `per_case_test.json`. Three test patients have empty ET ground truth.
*Fix:* nothing in the code. Understand that this convention makes ET means very sensitive to a few cases, and report medians alongside means (the ET HD95 median is about 2.4 mm). If the model really misses a large ET region, inspect that case's T1ce images.

**C5.** *Hypothesis:* PowerShell's execution policy blocks the `Activate.ps1` script, which is the default on new Windows machines.
*Fix (choose one):*
- Allow local scripts for your user only: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.
- Skip activation and call the venv's Python directly: `.\.venv\Scripts\python.exe -m pytest -q tests`.
- Use `cmd.exe` and run `.venv\Scripts\activate.bat`.

Activation only changes your shell's PATH. It is a convenience, not a requirement.

**C6.** *Hypothesis:* another program, or an older copy of the backend, is already listening on 8000.
*Check:* `netstat -ano | findstr :8000` shows the PID. Look the PID up in Task Manager.
*Fix:* stop that program if it is yours (e.g. an old uvicorn window), or start on a free port (`--port 8001`). If you change the port, remember the frontend proxy (C2) and, for Docker, set `BACKEND_PORT` / `FRONTEND_PORT` in `.env`.

**C7.** *Hypothesis:* activations for 32 slices at once do not fit in 6 GB.
*Fix:* keep the effective batch at 32 by trading batch size for accumulation:

```bash
python scripts/train.py configs/e3_swin_dicefocal.yaml \
    -o train.batch_size=16 -o train.grad_accum=2
```

or `batch_size=8, grad_accum=4`. The `-o` overrides are parsed by `load_config` in `src/training/config.py`. If memory is still short, enable gradient checkpointing with `-o model.grad_checkpoint=true`, which recomputes Swin block activations in the backward pass instead of storing them. Also close other GPU users, since the desktop and browser use VRAM too.

**C8.** *Hypothesis:* the demo cases are gone. Without `artifacts/samples/`, `/samples` returns an empty list. `UploadPanel` only renders the dropdown when the list is non-empty.
*Check:* open `http://localhost:8000/samples` and expect `{"samples": []}`.
*Fix:* restore the committed cases with `git checkout -- artifacts/samples` (or `git pull`); otherwise either upload your own BraTS-style NIfTI files through the "Upload MRI" section, or download MSD Task01, extract it to `data_raw/Task01_BrainTumour`, and run `python scripts/make_samples.py --n 5`. That copies five held-out **test** patients into `artifacts/samples/` with attribution. Then restart nothing; the list is read on every request.

**C9.** *Hypothesis:* the cropped 192 × 192 prediction was placed at (0, 0) of the 240 × 240 image instead of at the stored crop offsets. (240 − 192)/2 = 24 is a typical offset for a centred brain.
*Check:* did your script call `uncrop(probs, meta)`, or the full `Predictor.predict`, which already does it? Also check that you are not mixing the display `rot90` from the API with raw array orientation.
*Fix:* always use `uncrop` with the `CaseMeta` offsets `y0`, `x0` and `z_min`, or use the `"regions"` / `"labelmap"` returned by `Predictor.predict`, which are already in the original grid.

**C10.** *Hypothesis:* your script thresholds the three sigmoid outputs independently, so a voxel can be "TC" without being "WT", which is anatomically impossible. The API runs `regions_to_brats` followed by `brats_to_regions`, which guarantees ET ⊆ TC ⊆ WT.
*Check:* count the voxels where TC = 1 and WT = 0 in your masks.
*Fix:* apply the same hierarchy step, or use `Predictor.predict`. Note that the per-epoch validation inside training also uses the raw thresholded masks, while the final evaluation uses the nested ones. `test_predicted_regions_are_nested` checks the API's behaviour.

**C11.** *Hypothesis:* the operating system or tooling killed the process because RAM ran critically low. Process kills do not produce Python tracebacks. Contributing causes in this project's history were multiprocess DataLoader workers (about 1.7 GB each on Windows) and memmap pages charged to the process.
*Check:* Task Manager memory graphs, and the last line of the training log or `train_log.jsonl`.
*Fix:*
1. Re-run the **same** command. The trainer resumes from `last.pt` with the full optimiser, scheduler and RNG state, losing at most one epoch.
2. Use `loader: threads` (the default in `base.yaml`) with `num_workers: 0`.
3. Close memory-heavy applications.
4. Run experiments sequentially (`scripts/run_all.sh` does this deliberately).

**C12.** *Hypothesis:* nginx cannot reach `backend:8000`. During the first minute the backend is still starting (importing torch, loading the model; the HEALTHCHECK has a 40 s start period), and `depends_on` only waits for the container to *start*, not to be healthy. A permanent 502 means the backend crashed or is not listening.
*Check:* `docker compose ps` (is the backend "running" or "healthy"?), then `docker compose logs backend`. Note that a missing model does **not** cause 502: the API starts in degraded mode and `/health` explains why.
*Fix:* wait for startup, or fix the crash shown in the logs (e.g. a missing `.env`; compose requires `env_file: .env`, so run `cp .env.example .env`). Then `docker compose up --build` again.

**C13.** Not a bug. On the first request for a source (`pred` or `gt`), `InferenceService.meshes` computes the meshes: it Gaussian-smooths each region mask, runs marching cubes (increasing the step until there are at most 60,000 faces), converts the result to JSON, and caches it as `mesh_pred.json`. Later requests read the cached file. The Plotly library itself is also lazy-loaded the first time the tab opens (`lazy(() => import('./components/Mesh3D'))`), which adds a one-time download. Both delays are deliberate, to keep prediction and initial page load fast.

**C14.** The upload limit is per file and configurable. `_save_upload` counts bytes while streaming and raises 413 above `MAX_UPLOAD_MB` megabytes. The default is 200 (`backend/app/config.py`, `.env.example`). The other deployment has a lower `MAX_UPLOAD_MB`; the API tests, for example, set it to 5 so that a 6 MB file is rejected.
*Fix:* raise `MAX_UPLOAD_MB` in that deployment's environment (and keep nginx's `client_max_body_size 400m` larger than the whole multipart request), or compress the file. A normal BraTS volume is far below 200 MB as `.nii.gz`.

**C15.** In the MSD convention ET is label **3**.
- If the patient's MSD label contains ET (3) and is declared as BraTS, `validate_brats_labels` rejects 3, which is not in {0, 1, 2, 4}. The `ValueError` becomes **422 Invalid input**.
- If the patient has no ET, the labels are {0, 1, 2}, which also pass as BraTS, so the request succeeds but the meaning is swapped. MSD 1 is *oedema*, but it is read as BraTS 1, *necrotic core*. The ground-truth TC therefore becomes the oedema region, and TC Dice collapses. WT is the union of all non-zero labels either way, so WT Dice stays high.

*Fix:* choose "MSD (1 ED, 2 NET, 3 ET)" in the label-convention selector (form field `label_convention=msd`). The bundled samples always use `"msd"` automatically.

### Section D answers

**D1.** "The numbers aren't comparable, and I'd rather be precise than impressive. My 0.82 is mean Dice over WT, TC and ET on 72 held-out patients of the MSD BraTS 2016/2017 data, from my own split. Leaderboard numbers use different data, different test sets and evaluation servers, and come from 3D ensembles trained for days on large GPUs, usually with post-processing. My models are 7–9 M-parameter 2.5D networks trained from scratch on a 6 GB laptop GPU in under about two hours each, with no test-time augmentation, no ensembling and an untuned 0.5 threshold. WT Dice is 0.903, which is in a sensible range. What I'd point to is the method: no leakage, per-patient 3D evaluation in the original grid, model selection on validation, and paired significance tests."

**D2.** "The honest answer is: the evidence leans that way but doesn't prove it. With the same loss, Swin vs U-Net is +0.002, which is basically nothing. With Dice-Focal, E3 vs E1 is +0.009 with a 95% interval from −0.002 to +0.019, so I can't rule out zero. What I can say is that the hybrid has fewer parameters (7.0 M vs 8.1 M) and reaches similar or better Dice, and with Dice-Focal its WT HD95 is lower (5.0 vs 8.9 mm), meaning its boundaries have fewer far-off errors. On my resume I don't claim it's significantly better. To settle it I'd train several seeds per model and test on an external dataset."

**D3.** "Because it's a properly run negative result, which is useful. I built cross-attention from image features to frozen BiomedBERT embeddings of region definitions, and I designed a control, E5, with the same module but learned tokens. E4 was significantly worse than E3, E5 and E2. Then I tested why: zeroing, shuffling or randomising the text changed under half a percent of voxels, so the trained model ignored it. That makes sense, because the text was identical for every patient and carried no case information. The resume claim is that I implemented it, tested it with a control, and showed it didn't help with constant text. The real test needs paired patient-specific reports, like TextBraTS."

**D4.** "I'd say serving everything synchronously behind one lock in one worker. A prediction ties up a request for the whole inference, about 11 seconds on CPU, and requests queue one at a time. It's fine for a demo but it doesn't scale, and a slow client can't get a job ID and come back later. The fix is an async job API with a queue and GPU workers. On the ML side, the weakest choice is the single seed per experiment: it limits how strongly I can compare models."
(Other defensible answers: two training data pipelines across experiments; the 2.5D model having no 3D post-processing. Pick one and explain the fix.)

**D5.** "The split is at patient level, done once with a fixed seed and saved in `configs/split.json`. `assert_disjoint` raises an error if any patient appears in two sets, and it runs every time the split is loaded. Preprocessing statistics are computed per scan, not across the dataset, so no test information leaks through normalisation. The demo samples come from the test split and were never trained on. Model selection used validation patients only: the 25-patient monitor during training and the full validation split to choose E3. The test set was evaluated once per final checkpoint."

**D6.** "nnU-Net would almost certainly have scored higher. It's an auto-configured, heavily tuned 3D pipeline. But my goal was to understand and compare design choices under controlled conditions: a hybrid Swin encoder, a loss comparison, and the text-attention experiment, with identical data and protocol, on a 6 GB laptop GPU. Writing Swin myself let me adapt it to 12-channel 2.5D input and plug cross-attention into specific stages. For a product, I'd start from nnU-Net or MONAI's Swin-UNETR as a baseline, and I'd benchmark against nnU-Net if I continued."

**D7.** "The only learned component at runtime is the segmentation network: the Swin-UNet that outputs three probability maps per slice. Everything else is ordinary deterministic code:
- validation and preprocessing;
- un-cropping, the 0.5 threshold and the hierarchy step;
- metrics;
- the report text, which is a template filled with measured numbers;
- PNG rendering and marching-cubes meshes;
- the API and the frontend.

There's no language model and no prompts in the deployed system. BiomedBERT was only used offline, once, to produce fixed text embeddings for experiment E4, and the deployed E3 doesn't use text."

**D8.** "In this prototype, the user does. The output is a research prediction with a disclaimer, not a diagnosis. The design makes errors visible rather than hidden:
- the viewer shows the prediction over the original images, side by side with ground truth when it's supplied;
- the report says how many disconnected components there are and what the mean probability is;
- the confidence note says the probabilities are uncalibrated.

What it doesn't have is automatic quality control. I'd add calibration, uncertainty estimation (for example disagreement between test-time augmentation views) to flag low-confidence cases, out-of-distribution checks on the input, and, for any clinical use, a radiologist reviewing every result."

**D9.** "Partly, yes, and I say so. A single seed means I can't separate model differences from training randomness. The bootstrap I ran handles patient-sampling uncertainty, not training noise. That's why I only call a difference real when it's both significant and consistent with a mechanism. For example, E4 being worse holds against three different models, and I confirmed separately that the text is ignored. The Swin vs U-Net differences I explicitly report as not significant. Three to five seeds per experiment would be my first extra experiment."

**D10.** "Clicking Run sends `POST /api/predict/sample/BRATS_004`. The dev proxy or nginx strips `/api` and forwards it to FastAPI.
1. The endpoint loads the 4D NIfTI in a worker thread and calls the inference service.
2. The service converts the MSD label to BraTS and takes the GPU lock.
3. The predictor validates the four volumes, builds the brain mask, z-scores each modality, and crops to 192 by 192.
4. It runs the Swin-UNet in batches of 16 slices, each with its neighbours as 12 channels, in bf16, and applies a sigmoid.
5. It pastes the output back into the 240 by 240 by 155 grid, thresholds at 0.5 and enforces ET inside TC inside WT.
6. The service computes metrics against the label, builds the report, saves the arrays, NIfTI and JSON in a folder named by a random ID, and returns JSON.
7. React stores the ID in the URL hash, fetches the report, and the viewer requests two PNGs per panel: the FLAIR slice and the label slice. `colorize` maps labels 1, 2, 4 to yellow, red and blue on a canvas, drawn over the MRI."

**D11.** "First, decouple requests from inference: upload to object storage, put a job on a queue, return a job ID, and have autoscaled GPU workers that batch jobs, with the model optimised through ONNX or TensorRT. Results go to object storage with expiry, and metadata goes to a real database instead of local folders. Add authentication, per-tenant isolation, rate limits and audit logs, because it's medical data. Serve the frontend and slice images through a CDN; or, better, send a compressed volume once and render slices in the browser with WebGL, to cut millions of tiny requests. Add monitoring of latency, queue depth, GPU use and input data drift, versioned model rollouts, and of course clinical validation and regulatory clearance before any real use."

**D12.** "Multiple seeds plus an external test set. Every conclusion I draw depends on whether the differences are real, and right now that's the weakest part of the evidence. Three seeds per experiment and evaluation on, say, BraTS 2021 or UCSF-PDGM would tell me whether Swin and Dice-Focal really help, and how the model generalises to other scanners. After that I'd run text attention with real paired reports such as TextBraTS, and test a full 3D or larger-context model."

**D13.** "No. It's a research prototype. It was trained on one public dataset, its probabilities aren't calibrated, it requires already registered and skull-stripped inputs, and it has had no clinical validation or regulatory review. Every output says it's not a diagnosis. What it does show is the technical building block hospitals use in research, automated tumour volumetry, and an honest evaluation of it. Getting to clinical use would need external validation on local data, integration with DICOM and PACS, preprocessing for raw scans, uncertainty and failure detection, and approval as a medical device."

**D14.** "Each request gets its own random UUID and its own folder, so they never overwrite each other. Inference itself is serialised by a lock, so two simultaneous requests run one after the other; the second just waits longer. Other endpoints, like slices and reports, keep working because blocking work runs in a thread pool. If the same request is sent twice, the system does the work twice and creates two results with different IDs. There's no deduplication, so it isn't idempotent in the sense of returning the same ID, though the predictions themselves will be the same. Disk stays bounded because only the newest 50 results are kept. For production I'd add an idempotency key or content hash to return the existing result, and a queue instead of the lock."

**D15.** "They're different on purpose, because they serve different jobs. During training I need a cheap signal every epoch, so I compute per-patient 3D Dice on 25 fixed validation patients using the cropped cache, without the hierarchy step or HD95. For reporting I need the strictest protocol, so evaluation reads the original NIfTI files, works in the full 240 by 240 by 155 grid, enforces the hierarchy, computes all metrics, and covers all 73 validation and 72 test patients. Cropping loses no tumour voxels, so the two are close in definition. The gap you see, about 0.87 on the monitor vs 0.826 on the full validation split, is mainly because the monitor uses fewer patients and the best epoch was picked on those same patients, which makes it optimistic. That's exactly why I report the full-split and test numbers, not the monitor."

---

## Mastery Checklist

Tick an item only when you can explain it **out loud, without notes**, to someone who has never seen the project.

### Purpose and context
- [ ] I can explain what the project does in two sentences to a non-technical person.
- [ ] I can explain why brain tumour segmentation is hard to do by hand and why automation helps.
- [ ] I can explain who could use a tool like this and why it is only a research prototype.
- [ ] I can state the main limitations without being asked: data, 2.5D, single seed, no calibration, no clinical validation.

### Data
- [ ] I can explain what MSD Task01 is, where it comes from (BraTS 2016/2017), its licence (CC-BY-SA 4.0) and how many patients it has (484).
- [ ] I can explain what each of the four modalities shows and why all four are needed.
- [ ] I can write the MSD → BraTS label mapping and the WT/TC/ET definitions from memory.
- [ ] I can explain how the download was verified (size plus S3 multipart ETag).
- [ ] I can explain the 339/73/72 patient-level split and why slice-level splitting would leak.

### Preprocessing
- [ ] I can explain the validation checks: shapes, affines, finite values, constant volumes, label shape.
- [ ] I can explain how the brain mask is built and why that works for skull-stripped data.
- [ ] I can explain brain-only z-score normalisation with clipping, and why each part exists.
- [ ] I can explain the 192 × 192 crop, how it is centred, and how `uncrop` restores the original grid.
- [ ] I can explain the 2.5D 12-channel input and the edge-slice clamping.
- [ ] I can explain why training and serving share one preprocessing module.

### Model
- [ ] I can draw the Swin-UNet from memory: stems, 4 Swin stages with shapes, decoder with skips, head.
- [ ] I can explain patch embedding and patch merging, with the shapes at every stage.
- [ ] I can explain window attention, shifted windows and the attention mask.
- [ ] I can explain relative position bias and why stage 4 has no shift.
- [ ] I can explain why the Swin-T configuration was reduced, and quote the parameter counts.
- [ ] I can explain the U-Net baseline and why it is a fair comparison.

### Text-Spatial Attention
- [ ] I can explain cross-attention: queries from image tokens, keys and values from text tokens.
- [ ] I can explain where the 98 × 768 text tokens come from and that they are fixed for every patient.
- [ ] I can explain the gated residuals and why the gates start at 0.1.
- [ ] I can explain the E5 control and what E4 vs E5 isolates.
- [ ] I can explain the text-sensitivity test and its result (<0.5% voxels changed).

### Losses
- [ ] I can write and explain the batch soft Dice loss, including the smoothing term.
- [ ] I can write and explain the focal loss and why it is computed from BCE-with-logits.
- [ ] I can explain why the losses use sigmoid per region instead of softmax.

### Training
- [ ] I can explain tumour oversampling (6000 slices per epoch, 60% tumour).
- [ ] I can explain AdamW, warmup plus cosine, gradient accumulation and gradient clipping.
- [ ] I can explain bf16 autocast and why no GradScaler is needed.
- [ ] I can explain early stopping (patience 8 on a 25-patient validation monitor).
- [ ] I can explain resumable checkpoints, the atomic save, and what `last.pt` contains.
- [ ] I can explain the Windows memory problems and the threaded loader, GPU augmentation and seek+read fixes.

### Evaluation and statistics
- [ ] I can compute Dice, IoU, precision and recall from TP, FP and FN, and convert Dice to IoU.
- [ ] I can explain HD95 and the BraTS empty-mask convention (Dice 0/1, 373.13 mm).
- [ ] I can explain macro vs micro averaging and why specificity is uninformative here.
- [ ] I can quote the test mean Dice of E1–E5 and E3's WT/TC/ET Dice exactly.
- [ ] I can explain the paired bootstrap and which differences were significant.
- [ ] I can explain why E3 was chosen on validation, not on test.

### Inference
- [ ] I can trace `Predictor.predict` step by step: preprocess, batched 2.5D prediction, sigmoid, uncrop, threshold, hierarchy.
- [ ] I can explain why the threshold is fixed at 0.5 and that no other post-processing is used.
- [ ] I can explain exactly which parts are learned (the network) and which are deterministic code.

### Backend
- [ ] I can list every API endpoint and what it returns.
- [ ] I can explain the upload checks and their status codes (400, 413, 422) in order.
- [ ] I can explain `async` endpoints with `run_in_threadpool` and why blocking work must leave the event loop.
- [ ] I can explain the inference lock, the model loaded once at startup, and degraded mode.
- [ ] I can explain how results are stored on disk, how IDs are validated, and how pruning works.
- [ ] I can explain how the report is built and why it cannot hallucinate.

### Frontend
- [ ] I can explain the component structure: App, UploadPanel, SliceViewer, Mesh3D, ResultPanels, api.ts.
- [ ] I can explain how a slice is drawn: two PNG requests, `colorize`, canvas compositing, zoom and pan.
- [ ] I can explain how the 3D mesh is produced (marching cubes on the server) and shown (Plotly, lazy-loaded).
- [ ] I can explain the `/api` proxy in development (Vite) and in Docker (nginx).

### Deployment
- [ ] I can explain the two containers, the ports, the volumes and the read-only model mount.
- [ ] I can explain why the backend image is CPU-only and runs one worker as a non-root user.
- [ ] I can explain what `.env` does and why this project needs no secrets.
- [ ] I can run the project from a fresh clone, without the handbook, both locally and with Docker.

### Testing
- [ ] I can say how many tests exist (48) and what each test file covers.
- [ ] I can explain why the tests use synthetic phantoms and a tiny random model.
- [ ] I can name the tests that protect against leakage, bad uploads, path traversal and non-nested regions.

### Engineering decisions
- [ ] I can defend 2.5D vs 3D, the hybrid encoder, the from-scratch Swin, files vs database, CPU Docker, the lock, and lazy meshes, each with an alternative and its trade-off.
- [ ] I can explain the five most important changes for scaling to many users, in priority order.

### Limitations and honesty
- [ ] I can explain why the results are not comparable to the BraTS leaderboard.
- [ ] I can explain the Swin and loss results honestly as "consistent but not significant".
- [ ] I can present the text-attention result as a well-tested negative result.
- [ ] I never claim features the project does not have: database, authentication, language model, clinical validation.

### Interview delivery
- [ ] I can give the 2-minute, 5-minute and 10-minute explanations without notes.
- [ ] I can answer every Section D question aloud in under two minutes.
- [ ] I can say "I don't know, but here is how I would find out" calmly when a question goes beyond the project.
- [ ] I can point to the exact file for any feature an interviewer asks about.

### Final self-check
- [ ] **"I understand this project, I know how it works, I understand why I built it this way, I can explain its architecture, I can defend my decisions, and I can answer technical questions about its implementation."**
