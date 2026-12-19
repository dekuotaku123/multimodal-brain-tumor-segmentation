## Concept 11: Normalisation (z-score, LayerNorm, InstanceNorm)

### 1. Simple definition

**Normalisation** rescales numbers so that they have a standard centre and spread, usually mean 0 and standard deviation 1. It is done in two places: on the **input images** (z-score) and **inside the network** (normalisation layers).

### 2. Real-world analogy

Two teachers grade the same exam, one out of 20 and one out of 100. Before comparing students you convert both to "how far above or below the class average, measured in typical deviations". That is a z-score.

### 3. Why it exists

MRI intensities have **no fixed units**. The same tissue can be 300 on one scanner and 1200 on another. A network trained on one range fails on another. Inside networks, keeping activations in a stable range makes training faster and less fragile.

### 4. How it works internally

- **Z-score** of a value v: `(v − mean) / std`.
- **InstanceNorm** (used in conv blocks): for each image and each channel separately, normalise over the spatial positions, then apply a learned scale and shift (`affine=True`). It does not depend on other images in the batch, which suits small batches and images with different intensity statistics.
- **LayerNorm** (used in transformer blocks): for each token separately, normalise over its channels, then learned scale and shift. This is the standard for transformers because each token is treated as an independent vector.
- **BatchNorm** (not used): normalises over the batch; it behaves badly with small batches and differs between training and inference.

### 5. Why it matters in this project

The input z-score is computed **only over brain voxels** (the black background outside the brain would distort the mean and spread), then clipped to [−5, 5] so a few extreme voxels cannot dominate. The background is set back to exactly 0. That exact 0 is used later as a "brain mask" signal (augmentation only changes non-zero voxels).

### 6. Where it is used in the codebase

- `src/data/preprocess.py`: `normalize` (`CLIP = 5.0`).
- `src/models/blocks.py`: `nn.InstanceNorm2d(cout, affine=True)`.
- `src/models/swin.py` and `src/attention/text_spatial.py`: `nn.LayerNorm`.

### 7. Example from this project

```python
# src/data/preprocess.py, normalize
for i, m in enumerate(MODALITIES):
    v = vols[m]
    vals = v[brain]
    mu, sd = float(vals.mean()), float(vals.std())
    sd = sd if sd > 1e-6 else 1.0        # avoid dividing by zero
    z = np.clip((v - mu) / sd, -CLIP, CLIP)
    z[~brain] = 0.0
    out[i] = z
```

The test `test_preprocess_and_uncrop` checks that brain voxels end up with mean ≈ 0 and std ≈ 1.

### 8. Common interview questions

- **Why z-score inside the brain only?** The background is ~half the volume and all zeros; including it would shift the statistics.
- **Why clip to ±5?** To limit the influence of rare extreme intensities (artefacts, vessels).
- **Why InstanceNorm instead of BatchNorm?** Batch size is small (16) and scans differ in intensity; InstanceNorm is per-image.
- **LayerNorm vs InstanceNorm?** LayerNorm normalises each token across channels; InstanceNorm each channel across pixels.

---

## Concept 12: Class imbalance and the loss functions (BCE, Dice, Focal)

### 1. Simple definition

A **loss function** turns "how wrong is the prediction" into one number that training tries to make small. **Class imbalance** means one class (here background) is much more common than another (tumour). **BCE**, **Dice** and **Focal** are three loss functions that handle this in different ways.

### 2. Real-world analogy

If 99 of 100 squares on a map are "not forest", a lazy student who answers "not forest" everywhere scores 99%. You need a marking scheme that only rewards finding the forest. Dice is such a scheme. Focal loss is like a teacher who stops spending time on questions the student already answers easily and focuses on the hard ones.

### 3. Why it exists

Tumour voxels are roughly 1% of a brain volume, and enhancing tumour far less. A plain per-voxel loss is dominated by easy background voxels, so the network can learn to under-predict tumour.

### 4. How it works internally

Let `p` = predicted probability (after sigmoid), `g` = ground truth (0 or 1).

- **BCE** (binary cross-entropy): per voxel `−[g log p + (1−g) log(1−p)]`, averaged. Treats every voxel equally.
- **Soft Dice loss**: `1 − (2 Σ p·g + s) / (Σ p + Σ g + s)`. It measures overlap as a ratio, so the 99% background barely affects it. Here the sums run over the **whole batch and all pixels together** ("batch Dice"), per region, then averaged over WT/TC/ET. The smoothing term `s = 1` avoids division by zero when a region is absent.
- **Focal loss**: `−(1 − p_t)^γ log p_t`, where `p_t` is the probability given to the *true* class. When a voxel is already easy (`p_t` close to 1), `(1 − p_t)^γ` is near 0, so it contributes almost nothing. With γ = 2, a voxel predicted correctly at 0.9 is down-weighted 100×.
- This project combines them: **Dice+BCE** (E1, E2) and **Dice+Focal** (E3–E5), each with weights 1 and 1.

Why batch Dice? On a slice with no enhancing tumour, per-slice Dice is 0/0 territory: any tiny false positive gives Dice 0, a huge noisy penalty. Summing over the batch makes such slices only add their false positives to the denominator.

Numerical stability: focal loss is computed from **logits** via `binary_cross_entropy_with_logits`, which never computes `log(0)`. `p_t = exp(−BCE)` reconstructs the probability of the true class exactly.

### 5. Why it matters in this project

Loss choice is one of the five experiments: E3 (Dice+Focal) vs E2 (Dice+BCE) on the same architecture. E3 was +0.007 mean Dice and +0.016 TC Dice, a consistent direction but not statistically significant overall (the TC difference alone was significant in the bootstrap).

### 6. Where it is used in the codebase

`src/losses/dice_focal.py`: `soft_dice_loss`, `focal_loss`, `DiceFocalLoss`, `DiceBCELoss`, `build_loss`. Selected by `loss.name` in the YAML configs. Tests: `test_dice_focal_values`, `test_focal_matches_reference`, `test_focal_stable_extreme_logits`, `test_dice_bce_baseline`.

### 7. Example from this project

```python
# src/losses/dice_focal.py
def focal_loss(logits, target, gamma=2.0, alpha=None):
    logits, target = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = torch.exp(-bce)  # = p if g=1 else 1-p, computed stably
    loss = (1 - p_t) ** gamma * bce
    if alpha is not None:
        loss = (alpha * target + (1 - alpha) * (1 - target)) * loss
    return loss.mean()
```

The `.float()` calls matter: training runs in bf16 (Concept 14), but the loss is computed in float32 for accuracy. The test with logits of ±10,000 proves no NaN or infinity appears.

### 8. Common interview questions

- **Why not just BCE?** It is dominated by the abundant easy background voxels.
- **What does γ do in focal loss?** It controls how strongly easy examples are down-weighted; γ = 0 gives plain BCE.
- **Why batch-level Dice?** Avoids unstable Dice on slices where a region is absent.
- **Did the loss change help?** +0.007 mean Dice (E3 vs E2), consistent but not significant; TC improved significantly.

---

## Concept 13: Optimisers and the learning-rate schedule (AdamW, warmup + cosine, accumulation, clipping)

### 1. Simple definition

The **optimiser** decides how to change each weight using its gradient. The **learning-rate schedule** changes the step size over time. **Gradient accumulation** adds up gradients from several small batches before one update. **Gradient clipping** limits how large one update can be.

### 2. Real-world analogy

Walking down a foggy hill: **AdamW** remembers which way you have recently been going (momentum) and takes smaller steps on bumpy ground. **Warmup**: take tiny steps at first while you get your bearings. **Cosine decay**: as you near the valley floor, shorten your steps smoothly so you settle instead of overshooting. **Clipping**: never jump more than a fixed distance, even if the slope suddenly looks extreme.

### 3. Why it exists

Plain gradient descent with a fixed step is slow and unstable. Big early steps on randomly initialised weights (especially for transformers) can ruin training. Small GPUs cannot fit large batches, but large effective batches give smoother gradients.

### 4. How it works internally

- **AdamW**: keeps a running average of each weight's gradient and squared gradient, and scales each weight's step accordingly. "W" = decoupled **weight decay**: each step also shrinks weights slightly (×(1 − lr·wd)), which discourages overfitting.
- **Schedule** in `lr_lambda`: for the first 200 optimiser steps, the multiplier rises linearly from 1/200 to 1. After that, it follows half a cosine wave from 1 down to 0 at the final step.
- **Accumulation**: the loss is divided by 2 and `backward()` is called on two batches of 16 before one `opt.step()`, so the update equals one batch of 32.
- **Clipping**: if the combined length (norm) of all gradients exceeds 1.0, all gradients are scaled down proportionally.

Numbers: 6000 samples/epoch ÷ (16 × 2) = 188 optimiser steps per epoch (rounded up), 7520 steps for 40 epochs.

### 5. Why it matters in this project

Every experiment uses exactly the same optimiser settings (`configs/base.yaml`), so differences between experiments come from the architecture or loss, not from tuning.

### 6. Where it is used in the codebase

`src/training/trainer.py`: `lr_lambda`, `Trainer.__init__` (AdamW, LambdaLR), `Trainer.train` (accumulation and clipping). Settings in `configs/base.yaml`: `lr: 3.0e-4`, `weight_decay: 1.0e-4`, `warmup_steps: 200`, `grad_accum: 2`, `grad_clip: 1.0`.

### 7. Example from this project

```python
# src/training/trainer.py
def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return f
```

Note: the schedule is planned for the full 40 epochs. When early stopping ends a run earlier (E1 stopped after 15 epochs), the learning rate never reached its low final values. That is a small, honest caveat of the setup.

### 8. Common interview questions

- **Why warmup?** Random initial weights give unreliable gradients; small first steps avoid divergence, which matters especially for transformers.
- **Adam vs AdamW?** AdamW applies weight decay directly to the weights instead of mixing it into the gradient, which regularises properly.
- **What does gradient accumulation give you?** A larger effective batch (32) without the memory of a larger real batch.
- **Why clip gradients?** One bad batch cannot cause a huge destabilising update.

---

## Concept 14: Mixed precision (bf16 autocast)

### 1. Simple definition

Computers store decimal numbers in formats of different sizes. **float32** uses 32 bits and is precise. **bfloat16** (bf16) uses 16 bits: half the memory, and much faster on modern GPUs, but less precise. **Mixed precision** runs most of the network in bf16 and keeps sensitive parts in float32. **Autocast** does this automatically.

### 2. Real-world analogy

Rounding prices to the nearest euro while shopping is fast and good enough; for the final bank transfer you use exact cents.

### 3. Why it exists

Speed and memory. Tensor cores on NVIDIA GPUs process 16-bit math several times faster than 32-bit.

### 4. How it works internally

Inside `torch.autocast(device_type, dtype=torch.bfloat16)`, PyTorch runs matrix multiplies and convolutions in bf16, but keeps reductions like softmax and normalisations in float32 where needed. bf16 keeps the same **range** as float32 (8 exponent bits), only fewer precision bits. So, unlike float16, it does not need **loss scaling** to stop small gradients from underflowing to zero. The weights themselves stay in float32.

### 5. Why it matters in this project

It made training fit comfortably in 6 GB (peak about 1.1–1.2 GB at batch 16) and faster. The loss is explicitly computed in float32 (`logits.float()`), and inference also uses bf16 autocast on GPU. On CPU (Docker backend), autocast is disabled (`use_amp = amp and device.type == "cuda"`).

### 6. Where it is used in the codebase

`src/training/trainer.py` (`use_amp`, `torch.autocast`), `src/inference/predictor.py` (`predict_slices`), `scripts/benchmark_models.py`. `scripts/export_model.py` converts saved floating-point weights to float32 (`v.float()`).

### 7. Example from this project

```python
# src/inference/predictor.py, predict_slices
use_amp = amp and device.type == "cuda"
# ...
with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
    logits = model(x)
out[:, s:s + len(zs)] = torch.sigmoid(logits.float()).cpu().numpy() \
    .transpose(1, 0, 2, 3)
```

### 8. Common interview questions

- **bf16 vs fp16?** bf16 has float32's range (no loss scaling needed) but fewer precision bits.
- **Which parts stay float32?** The weights, the loss computation, and ops that autocast keeps in float32.
- **Does mixed precision change accuracy?** Usually negligibly for segmentation; it was used for all experiments, so comparisons are fair.

---

## Concept 15: Overfitting, validation, early stopping and data augmentation

### 1. Simple definition

**Overfitting** is when a model memorises the training examples instead of learning general rules, so it does worse on new data. A **validation set** is data held aside to measure performance on unseen examples during development. **Early stopping** ends training when validation stops improving. **Data augmentation** creates slightly modified copies of training examples (flips, brightness changes) so the model sees more variety.

### 2. Real-world analogy

A student who memorises last year's exam answers (overfitting) fails a new exam. A teacher gives practice tests the student has never seen (validation) and stops the cramming when practice scores stop rising (early stopping). Practising with reworded questions (augmentation) helps the student learn the ideas rather than the wording.

### 3. Why it exists

What matters is performance on **future patients**, so we need an honest estimate of it and ways to prevent memorisation.

### 4. How it works internally

**Three-way split by patient** [[IMPLEMENTED]]: 339 train, 73 validation, 72 test. All slices of one patient are in exactly one split. If slices from one patient were in both train and test, neighbouring slices (almost identical) would leak answers and inflate the test score. `assert_disjoint` checks there is no overlap every time the split is loaded.

**Per-epoch validation**: after each epoch, the model predicts 25 fixed validation patients (a random but fixed subset of the 73, for speed) and computes per-patient 3D Dice. This "monitor" decides which epoch is saved as `best.pt`.

**Early stopping**: if the validation mean Dice does not improve for 8 epochs in a row (`patience: 8`), training stops.

**Model selection** used the **full** validation split (73 patients): E3 had the best mean Dice (0.826) and was deployed. The **test split** was evaluated once per final model and never used to choose anything.

**Augmentation** (training only, each with probability 0.5): left-right flip, anterior-posterior flip, and a per-modality intensity scale in [0.9, 1.1] and shift in [−0.1, 0.1], applied only to brain voxels and identically to the 3 context slices of the same modality. Flips are applied to the target masks too; intensity changes are not (they do not move anything).

**Tumour oversampling**: 60% of the 6000 slices drawn each epoch contain tumour. Many brain slices have no tumour; without oversampling the model would see mostly empty slices.

### 5. Why it matters in this project

These choices are why the reported test numbers can be trusted as an estimate for new patients from the same data distribution.

### 6. Where it is used in the codebase

`src/data/split.py` (`patient_split`, `assert_disjoint`, `load_split`), `configs/split.json`, `src/training/trainer.py` (`validate_cases`, `bad_epochs`, `patience`), `src/training/gpu_aug.py` (`gpu_augment`), `src/data/dataset.py` (`_augment` CPU version, `resample` oversampling).

### 7. Example from this project

```python
# src/training/gpu_aug.py
def gpu_augment(x, y, n_mod=4):
    B, C = x.shape[:2]
    dev = x.device
    for dim in (-1, -2):
        f = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
        x = torch.where(f, x.flip(dim), x)
        y = torch.where(f, y.flip(dim), y)
    m = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
    reps = C // n_mod
    scale = (1 + (torch.rand(B, n_mod, device=dev) * 0.2 - 0.1)).repeat(1, reps)
    shift = (torch.rand(B, n_mod, device=dev) * 0.2 - 0.1).repeat(1, reps)
    scale, shift = scale[:, :, None, None], shift[:, :, None, None]
    xi = torch.where(x != 0, x * scale + shift, torch.zeros_like(x))
    return torch.where(m, xi, x), y
```

(The last lines are slightly reformatted for width; the logic is the code's.) `repeat(1, reps)` copies each modality's scale to its 3 context slices, so the same modality gets the same change on all three slices.

Epochs run because of early stopping: E1 15, E2 33, E3 40 (never triggered), E4 20, E5 23.

### 8. Common interview questions

- **Why split by patient and not by slice?** Adjacent slices are almost identical; slice-level splitting leaks information and inflates scores.
- **Why validate on 25 patients but select on 73?** 25 is fast enough to run every epoch; the full split gives a less noisy final choice.
- **Why not rotations or elastic deformations?** Kept cheap and label-safe on a laptop budget; they are possible improvements [[PROPOSED]].
- **Was the test set ever used for decisions?** No; the deployed model was chosen on validation.

---

## Concept 16: Evaluation metrics (Dice, IoU, precision, recall, specificity, HD95, macro vs micro)

### 1. Simple definition

Metrics compare the predicted mask with the expert's mask (**ground truth**). Each answers a different question: How much do they overlap? Did we miss tumour? Did we add false tumour? How far off are the boundaries?

### 2. Real-world analogy

Comparing two people's outlines of a lake on a map: Dice/IoU = how much the two lakes overlap; precision = how much of my lake is real lake; recall = how much of the real lake I found; HD95 = the (almost) largest distance between the two shorelines.

### 3. Why it exists

No single number captures everything. A model can have good overlap but a stray false blob far away; only a distance metric like HD95 reveals that.

### 4. How it works internally

Count voxels: **TP** (true positive: predicted and real), **FP** (predicted, not real), **FN** (missed), **TN** (correctly empty).

| Metric | Formula | Meaning |
|---|---|---|
| Dice | 2TP / (2TP + FP + FN) | Overlap, 0 to 1 |
| IoU | TP / (TP + FP + FN) | Stricter overlap |
| Precision | TP / (TP + FP) | How much predicted is correct |
| Recall (sensitivity) | TP / (TP + FN) | How much real tumour was found |
| Specificity | TN / (TN + FP) | How much background stays background |

**HD95**: find the surface voxels of each mask (mask minus its eroded version), measure for every surface voxel the distance (in mm) to the nearest surface voxel of the other mask, pool both directions, and take the 95th percentile. Using 95% instead of the maximum ignores a few outliers.

**Empty masks (BraTS convention)**: if both prediction and ground truth are empty, Dice = 1 and HD95 = 0 (perfectly correct "no tumour"). If exactly one is empty, Dice = 0 and HD95 = 373.13 mm (the diagonal of the 240×240×155 volume).

**Macro vs micro**: macro = compute the metric per patient, then average (each patient counts equally). Micro = add up TP/FP/FN over all patients first, then compute once (big tumours dominate). The project reports macro as the main number and micro too.

Specificity is close to 1 for every model (≈0.999) because the background is enormous; it is reported but not informative.

### 5. Why it matters in this project

All result tables use these definitions. Knowing the empty-mask rule explains a surprising number: ET HD95 means are about 19–26 mm while the ET HD95 **median** is about 2.4 mm. A few patients where exactly one of prediction/ground truth is empty each count as 373 mm and pull the mean up.

### 6. Where it is used in the codebase

`src/evaluation/metrics.py`: `confusion`, `_surface`, `hd95`, `region_metrics`, `case_metrics`, `aggregate`, `HD_MAX`. Used by `scripts/evaluate.py`, `src/training/trainer.py` (`validate_cases`, Dice only) and `backend/app/service.py` (when a label is uploaded). Tests: `tests/test_metrics_report.py`.

### 7. Example from this project

```python
# src/evaluation/metrics.py, hd95 (core)
idx = np.argwhere(pred | gt)
lo = np.maximum(idx.min(0) - 2, 0)          # crop to joint bounding box
hi = idx.max(0) + 3
sl = tuple(slice(a, b) for a, b in zip(lo, hi))
p, g = pred[sl], gt[sl]
sp, sg = _surface(p), _surface(g)
dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
d = np.concatenate([dt_g[sp], dt_p[sg]])
return float(np.percentile(d, 95))
```

The **distance transform** (`distance_transform_edt`) computes, for every voxel, the distance to the nearest surface voxel in one pass, which is much faster than comparing every pair of surface points. Cropping to the bounding box first makes it faster still. `sampling=spacing` gives distances in millimetres. The test `test_hd95_shift` checks that shifting a cube by 3 voxels gives HD95 ≈ 3, and ≈ 6 when the spacing along that axis is 2 mm.

E3 test results: WT Dice 0.903, TC 0.813, ET 0.750, WT HD95 5.0 mm.

### 8. Common interview questions

- **Dice vs IoU?** Monotonically related (Dice = 2·IoU/(1+IoU)); Dice is the BraTS standard.
- **Why HD95 instead of the maximum Hausdorff distance?** The maximum is dominated by single outlier voxels.
- **Why is mean ET HD95 so large?** Empty-mask cases are scored 373 mm; the median (≈2.4 mm) shows typical behaviour.
- **Macro or micro?** Macro: each patient counts equally, which matches the clinical question "how well for a typical patient".

---

## Concept 17: Statistical significance with the paired bootstrap

### 1. Simple definition

A **statistically significant** difference is one unlikely to be caused by luck (which patients happened to be in the test set). The **bootstrap** estimates that luck by re-sampling the test patients many times. **Paired** means both models are compared on the same re-sampled patients.

### 2. Real-world analogy

Two archers shoot at the same 72 targets. To check whether archer A is really better, you repeatedly pick 72 targets at random from those 72 (some twice, some not at all) and compare their scores on that pick. If A wins in almost every re-draw, A is really better.

### 3. Why it exists

With 72 patients and one training run per model, a difference of 0.005 Dice could easily be noise. Reporting only averages would over-claim.

### 4. How it works internally

1. For each patient, compute `diff = Dice_A − Dice_B`.
2. 10,000 times: draw 72 patient indices with replacement and average their diffs.
3. The 2.5th and 97.5th percentiles of those 10,000 averages form the **95% confidence interval** (CI).
4. If the CI does not contain 0, the difference is called significant.

Pairing matters: some patients are hard for every model. Comparing per patient removes that shared difficulty, which makes the test much more sensitive.

### 5. Why it matters in this project

It turns the results into honest claims:
- Swin vs U-Net (E3 − E1): +0.009, CI [−0.002, +0.019] — **not significant**.
- Dice+Focal vs Dice+BCE (E3 − E2): +0.007, CI [−0.002, +0.016] — **not significant**.
- Text TSA is worse: E3 − E4 +0.015, CI [+0.005, +0.023] — **significant**.

Limitation: the bootstrap captures patient-sampling noise, not training randomness (only one seed per model).

### 6. Where it is used in the codebase

`scripts/paired_stats.py` → `artifacts/results/paired_bootstrap_test.md` and `.json`.

### 7. Example from this project

```python
# scripts/paired_stats.py
idx = rng.integers(0, n, (n_boot, n))          # 10000 x 72 resample indices
# ...
diff = data[a][1][r] - data[b][1][r]           # per-patient differences
boots = diff[idx].mean(1)                      # 10000 bootstrap means
lo, hi = np.percentile(boots, [2.5, 97.5])
```

The same `idx` matrix is reused for every comparison, and a fixed seed (0) makes the output reproducible.

### 8. Common interview questions

- **Why paired?** Per-patient difficulty is shared; pairing removes it and increases sensitivity.
- **What does the CI tell you?** The range of plausible true mean differences given patient sampling.
- **What does it not capture?** Variance from training randomness (seeds); that would need multiple runs.

---

## Concept 18: Inference vs training

### 1. Simple definition

**Training** changes the weights. **Inference** uses the finished, fixed weights to make predictions on new data.

### 2. Real-world analogy

Training is the trainee's years of practice. Inference is the trainee, now qualified, reading a new patient's scan. Nothing about the trainee changes during a single reading.

### 3. Why it exists

Production use only needs predictions; it must be fast, deterministic and must not change the model.

### 4. How it works internally

Three switches change between training and inference in PyTorch:

- `model.eval()`: turns off training-only behaviour, here **DropPath** (stochastic depth), so predictions are deterministic.
- `@torch.no_grad()`: does not store intermediate values for backpropagation, which saves memory and time.
- **Threshold**: probabilities are turned into masks with a fixed 0.5 (decided in advance, not tuned on validation or test).

Then the only post-processing: **hierarchy enforcement**. A voxel predicted ET is forced into TC and WT; one predicted TC is forced into WT. This is done by converting the three masks into a single BraTS label map (ET → 4, TC → 1, WT → 2, inner regions taking priority) and back.

### 5. Why it matters in this project

The web app only does inference, using the exported `deploy/model.pt` (weights and config only; no optimiser state). Hierarchy enforcement guarantees that report volumes are consistent (ET ≤ TC ≤ WT), which the API test `test_predicted_regions_are_nested` checks.

### 6. Where it is used in the codebase

`src/inference/predictor.py` (`predict_slices`, `load_checkpoint_model`, `Predictor.predict`), `src/data/labels.py` (`regions_to_brats`), `scripts/export_model.py`.

### 7. Example from this project

```python
# src/inference/predictor.py, Predictor.predict
probs = uncrop(probs_crop, meta)  # (3,X,Y,Z)
raw = (probs > self.threshold).astype(np.uint8)
# hierarchy enforcement (the only post-processing): TC <- TC u ET,
# WT <- WT u TC u ET
labelmap = regions_to_brats(raw)
regions = brats_to_regions(labelmap)
```

On the RTX 4050 the deployed model processes about 445 slices per second; a whole patient (~140 brain slices) takes about 1–2 seconds of model time. In the CPU Docker container a full prediction takes about 11 seconds.

### 8. Common interview questions

- **What does `model.eval()` change in your model?** It disables DropPath; there is no BatchNorm or Dropout that would change otherwise.
- **Why a fixed threshold of 0.5?** Chosen a priori so test results are not optimistically tuned.
- **What post-processing do you apply?** Only hierarchy enforcement; no connected-component filtering or TTA.

---

## Concept 19: Reproducibility

### 1. Simple definition

**Reproducibility** means someone else (or you, later) can rerun the work and get the same results, or at least verify how they were produced.

### 2. Real-world analogy

A good recipe lists exact quantities, oven temperature and timing. "Some flour, bake until done" is not reproducible.

### 3. Why it exists

Results that cannot be reproduced cannot be trusted or debugged. In ML, randomness (weight initialisation, data sampling, augmentation) makes this harder.

### 4. How it works internally

The project uses several layers:

- **Seeds**: `seed_everything(42)` seeds Python, NumPy and PyTorch (CPU and CUDA).
- **Saved RNG state**: every `last.pt` stores the random-generator states of Python, NumPy, torch, CUDA and the dataset sampler, so a resumed run continues the same random sequence.
- **Fixed split file**: `configs/split.json` is committed; anyone gets the same 339/73/72 patients.
- **Configs saved with checkpoints**: `config.json` in each experiment folder, and the config inside every checkpoint.
- **Checksums**: the dataset download is verified against the S3 multipart ETag; the deployed model's SHA-256 is recorded in `model_card.json`; `prepare_data.py` records an MD5 per input image.
- **Logs**: `train_log.jsonl` has one JSON line per epoch.

Honest limit: GPU kernels can be non-deterministic, so bit-identical results are not guaranteed, and only one seed per experiment was run.

### 5. Why it matters in this project

It lets you defend every number in the README: each comes from a file in `artifacts/` that a script produced.

### 6. Where it is used in the codebase

`src/training/trainer.py` (`seed_everything`, `_state`, `_maybe_resume`), `src/data/split.py`, `configs/split.json`, `scripts/verify_download.py`, `scripts/export_model.py`, `scripts/prepare_data.py`.

### 7. Example from this project

```python
# src/training/trainer.py, Trainer._state (part)
"rng": {"py": random.getstate(), "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else None,
        "ds": self.train_ds.rng.bit_generator.state},
```

### 8. Common interview questions

- **How do you make training resumable without changing results?** Save model, optimiser, scheduler, epoch, early-stopping counters and all RNG states, then restore them.
- **How do you know the dataset download was not corrupted?** Size check plus recomputing the S3 multipart ETag (MD5 of per-part MD5s).
- **Are your results bit-reproducible?** Not guaranteed (GPU non-determinism, single seed), but every number is traceable to a script and file.
