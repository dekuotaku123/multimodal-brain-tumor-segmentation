## 7.2 Model and training decisions

### Decision 9: Sigmoid multi-label outputs for nested regions instead of softmax classes

**DECISION:** The network outputs three independent channels — WT, TC, ET — each passed through a sigmoid (a function that maps any number to a probability between 0 and 1), rather than one softmax over four exclusive classes (background, edema, necrosis, enhancing).

**WHY IT WAS NECESSARY:** The quantities that are evaluated and clinically tracked are the **nested regions**: whole tumour contains tumour core, which contains enhancing tumour. A voxel of enhancing tumour belongs to all three at once. Softmax forces exactly one class per voxel, which does not match how the regions are measured.

**CHOSEN APPROACH:** The head is a 1x1 convolution to 3 channels (`self.head = nn.Conv2d(24, out_channels, 1)`). Targets are built with `brats_to_regions` (WT = labels 1, 2, 4; TC = 1, 4; ET = 4). Losses are computed per region. At inference, each region is thresholded at 0.5, then `regions_to_brats` / `brats_to_regions` enforce ET ⊆ TC ⊆ WT.

**ALTERNATIVE 1:** Softmax over 4 exclusive labels, then build regions from the label map. *Pros:* nesting is automatic; standard in nnU-Net. *Cons:* the loss optimises individual labels, not the evaluated regions; small labels like enhancing tumour get less direct optimisation.

**ALTERNATIVE 2:** Three separate models, one per region. *Pros:* each specialised. *Cons:* 3x the cost; no shared features; still needs nesting enforcement.

**WHY THE CHOSEN APPROACH WON:** It optimises exactly what is evaluated (region Dice), as many BraTS-winning methods do, and nesting is restored with a tiny, tested post-processing step.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** When the downstream user needs exclusive tissue classes (e.g. necrosis volume itself), softmax labels are more natural.

**AT MILLIONS OF USERS:** No change in principle; monitor how often nesting is violated before enforcement, as a model-health signal.

**INTERVIEW QUESTION:** "Why sigmoid instead of softmax for segmentation?"

**INTERVIEW ANSWER:** "Because the targets overlap. An enhancing voxel is also tumour core and also whole tumour, and those three nested regions are what BraTS evaluates. With sigmoid, each region gets its own probability and its own Dice term. The one downside is that the three outputs can disagree, so after thresholding I convert to a label map where the inner region wins and back, which guarantees ET inside TC inside WT."

### Decision 10: Dice + Focal loss (compared against Dice + BCE)

**DECISION:** Train with the sum of a batch-level soft Dice loss and a sigmoid focal loss (γ = 2), and keep Dice + binary cross-entropy (BCE) as the baseline loss for E1 and E2.

**WHY IT WAS NECESSARY:** Tumour is about 1% of voxels, enhancing tumour far less. Plain per-pixel losses (like BCE) are dominated by millions of easy background pixels. Dice measures overlap, so it ignores background size, but alone it can give noisy gradients and is undefined for empty slices.

**CHOSEN APPROACH:** In `src/losses/dice_focal.py`:
- **Batch soft Dice**: sums over the whole batch and all pixels before dividing, plus a smoothing constant of 1. An empty slice does not produce a 0/0 Dice on its own; an empty batch with an empty prediction gives loss ≈ 0.
- **Focal loss**: computed from `binary_cross_entropy_with_logits`, with `p_t = exp(-bce)` and weight `(1 - p_t)^2`. Easy pixels (p_t near 1) get almost no weight, so learning concentrates on hard, uncertain pixels at tumour boundaries. Computing from logits keeps it finite even at logits of ±10,000 (tested).
- Both are computed in float32 even under bf16 autocast.

**ALTERNATIVE 1:** Dice + BCE (the baseline). *Pros:* standard, simple. *Cons:* BCE weights all pixels equally.

**ALTERNATIVE 2:** Tversky or generalised Dice loss. *Pros:* tunable false-positive/false-negative balance; class reweighting. *Cons:* more hyperparameters to tune without enough compute for proper search.

**WHY THE CHOSEN APPROACH WON:** It targets both overlap and hard pixels. On the same architecture, E3 (Dice + Focal) vs E2 (Dice + BCE) was +0.007 mean Dice and +0.016 TC Dice — TC significantly better in the per-region bootstrap, mean not significant — and WT HD95 fell from 10.1 to 5.0 mm.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** If false negatives were clinically much worse than false positives, a Tversky loss with a higher false-negative weight.

**AT MILLIONS OF USERS:** Loss choice is a training-time concern; at scale you would run a proper hyperparameter search with several seeds.

**INTERVIEW QUESTION:** "What does the focal term add on top of Dice?"

**INTERVIEW ANSWER:** "Dice is a global overlap score: it doesn't care how many background pixels there are, which is good for imbalance, but it gives every pixel's gradient through a ratio. Focal loss is per pixel but multiplies each pixel's cross-entropy by one minus its confidence squared, so the millions of easy background pixels contribute almost nothing and the gradient focuses on the uncertain boundary pixels. In my results it helped mainly the tumour core and the boundary distance, although the mean Dice gain wasn't statistically significant."

### Decision 11: AdamW, warmup + cosine schedule, bf16, gradient accumulation and clipping

**DECISION:** Optimise with AdamW (learning rate 3e-4, weight decay 1e-4), 200 warmup steps then cosine decay over the planned 40 epochs, bf16 autocast, batch 16 with 2-step gradient accumulation (effective batch 32), and gradient-norm clipping at 1.0.

**WHY IT WAS NECESSARY:** Transformers are sensitive to the start of training: large updates while attention weights are random can destabilise them. Memory limited the physical batch size. Training had to be fast on a laptop.

**CHOSEN APPROACH:** In `src/training/trainer.py`: `torch.optim.AdamW`; `lr_lambda` returns a linear ramp `(step + 1) / warmup` and then `0.5 * (1 + cos(pi * progress))`; the loss is divided by `grad_accum` and the optimizer steps every 2 batches; `clip_grad_norm_(..., 1.0)` before each step; autocast in bf16 on CUDA.

**ALTERNATIVE 1:** Plain Adam/SGD with a constant learning rate. *Pros:* fewer settings. *Cons:* transformers often train poorly without warmup; no decay means noisier final weights.

**ALTERNATIVE 2:** Larger real batch with float32 and no accumulation. *Pros:* simpler. *Cons:* more memory, slower.

**WHY THE CHOSEN APPROACH WON:** It is the standard recipe for training vision transformers, cheap, and it worked without tuning. bf16 needs no loss scaler because it keeps float32's exponent range.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** For very long schedules, one-cycle or step schedules; for huge models, sharded optimisers.

**AT MILLIONS OF USERS:** Not a serving issue. For training at scale: distributed data parallel, larger batches with learning-rate scaling, and mixed precision across GPUs.

**INTERVIEW QUESTION:** "Why gradient accumulation?"

**INTERVIEW ANSWER:** "To get the stability of a batch of 32 while only holding 16 samples in memory. I run two forward-backward passes of 16, dividing the loss by two so the gradients add up to the average over 32, and only then take an optimizer step. Combined with warmup, clipping and bf16, that's a standard, stable recipe for a small transformer on a small GPU."

### Decision 12: Early stopping on per-patient 3D validation Dice, model selection on the full validation split

**DECISION:** After every epoch, compute per-patient 3D Dice on a fixed random subset of 25 validation patients; keep `best.pt` when the mean improves; stop after 8 epochs without improvement. Choose the model to deploy by mean Dice on the **full** validation split (73 patients), never by test results.

**WHY IT WAS NECESSARY:** Training too long overfits; training too short underfits. You need a signal that matches the final metric. Slice-level loss is a poor proxy for patient-level 3D Dice. Evaluating all 73 validation patients every epoch would cost too much time.

**CHOSEN APPROACH:** `validate_cases` runs `predict_slices` on each of the 25 patients' cached volumes and computes Dice per region with `case_metrics`. `Trainer.train` compares `val["mean_dice"]` with `self.best`, counts `bad_epochs`, and stops at `patience` = 8. After training, `scripts/evaluate.py` evaluates each `best.pt` on the full validation split and the test split, in the original grid. E3 had the best full-validation mean Dice (0.826) and was exported.

**ALTERNATIVE 1:** Select by validation loss. *Pros:* cheap. *Cons:* loss is not the metric; it can improve while Dice does not.

**ALTERNATIVE 2:** Train a fixed number of epochs and take the last checkpoint. *Pros:* simple. *Cons:* may overfit or waste time.

**WHY THE CHOSEN APPROACH WON:** It optimises the real target metric at affordable cost, and it keeps the test set clean.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** With more compute, validate on all 73 each epoch, or average the last few checkpoints.

**AT MILLIONS OF USERS:** Model selection becomes an offline evaluation gate in a release pipeline: a new model only ships if it beats the current one on a frozen validation suite, per site and per subgroup.

**INTERVIEW QUESTION:** "How did you avoid overfitting to the test set?"

**INTERVIEW ANSWER:** "The test set never influenced any decision. Early stopping used 25 fixed validation patients, the deployed model was chosen by mean Dice on all 73 validation patients — E3 won with 0.826 — and only then did I look at test numbers. Interestingly E5 is marginally higher on test, 0.823 versus 0.822, but I kept E3 because choosing by test would be leakage."

### Decision 13: Resumable training with atomic checkpoint writes

**DECISION:** Save a full `last.pt` after every epoch — model, optimizer, scheduler, early-stopping counters, history, config and all random-number-generator states — via a temporary file plus atomic rename; save a lighter `best.pt` when validation improves. Re-running the same command resumes.

**WHY IT WAS NECESSARY:** Training runs took up to about two hours each on a laptop. They were interrupted several times (processes killed when the machine ran low on memory). Restarting from zero each time would have wasted hours.

**CHOSEN APPROACH:** `Trainer._state` collects everything. `_save` writes `last.pt.tmp`, then `tmp.replace(self.out / "last.pt")`. `_maybe_resume` restores all of it, including Python, NumPy, PyTorch, CUDA and the dataset sampler RNG states, so the resumed run continues with the same random sequence.

**ALTERNATIVE 1:** Save only the model weights. *Pros:* smaller files. *Cons:* resuming resets the optimizer's momentum, the LR schedule and patience; the run is no longer equivalent.

**ALTERNATIVE 2:** Write directly to `last.pt`. *Pros:* one line. *Cons:* a crash during the write leaves a corrupted checkpoint and loses everything.

**WHY THE CHOSEN APPROACH WON:** Each interruption cost at most one epoch, and no checkpoint was ever corrupted.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** Never weaker. In the cloud, you would also copy checkpoints to object storage.

**AT MILLIONS OF USERS:** Training on spot/pre-emptible cloud GPUs depends on exactly this pattern.

**INTERVIEW QUESTION:** "What happens if training is killed in the middle of saving?"

**INTERVIEW ANSWER:** "Nothing bad. I write to last.pt.tmp and then rename it over last.pt. A rename on the same filesystem is atomic, so last.pt is always either the complete previous epoch or the complete new one. On restart the trainer restores the model, optimizer, scheduler, early-stopping counters and every RNG state, so it continues as if nothing happened. That actually happened several times during this project."

### Decision 14: A threaded batch loader with GPU augmentation instead of DataLoader worker processes

**DECISION:** For the later experiments (E4, E5, E2), assemble batches in background **threads** (`ThreadedBatchLoader`) and perform augmentation on the **GPU** (`gpu_augment`), instead of PyTorch `DataLoader` worker processes with CPU augmentation.

**WHY IT WAS NECESSARY:** Measured: CPU loading plus augmentation took about 11 ms per slice, about 66 s per epoch serially, leaving the GPU idle. The usual fix — `DataLoader` with worker processes — on Windows starts each worker by re-importing PyTorch (roughly 1.7 GB of RAM each), which repeatedly pushed the 16 GB machine into low-memory process kills.

**CHOSEN APPROACH:** `ThreadedBatchLoader` uses a `ThreadPoolExecutor` (8 threads) and keeps up to 8 batches prefetched in a queue, preserving the epoch order. Threads share memory, so no extra copies of PyTorch. The dataset returns raw float16 slices (`raw=True`). `gpu_augment` then applies, per sample, left-right and front-back flips (p = 0.5 each) and, with p = 0.5, per-modality intensity scale U(0.9, 1.1) and shift U(-0.1, 0.1), identical across the three context slices and only inside the brain. A test checks these exact properties. This made training about 2.5x faster.

**ALTERNATIVE 1:** `DataLoader` with `num_workers > 0`. *Pros:* the standard. *Cons:* on Windows, high RAM per worker; memory kills.

**ALTERNATIVE 2:** Preload all data on the GPU, or use NVIDIA DALI. *Pros:* fastest. *Cons:* data does not fit; DALI adds a heavy dependency and has limited Windows support.

**WHY THE CHOSEN APPROACH WON:** It removed the data bottleneck within the memory limits, with no new dependencies, and the same augmentation as before.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** On Linux (fork-based workers share memory), the standard `DataLoader` with workers is fine.

**AT MILLIONS OF USERS:** Training scale: multi-node data pipelines; this is not a serving concern.

**INTERVIEW QUESTION:** "Why threads in Python? Doesn't the GIL stop them running in parallel?"

**INTERVIEW ANSWER:** "The global interpreter lock stops two threads running Python bytecode at the same time, but file reads and NumPy operations release it. My loader threads mostly wait on disk I/O and copy bytes, so they overlap well with the GPU. The heavy augmentation runs on the GPU anyway. Processes would have avoided the GIL entirely, but on Windows each worker cost about 1.7 GB, which my machine couldn't afford."

### Decision 15: Text-Spatial Attention with a gated residual, tested against a learned-token control

**DECISION:** Implement a cross-attention module (TSA) in which image features attend to text-token embeddings, insert it on the two deepest encoder stages with **gated residual connections**, and evaluate it against an identical module whose tokens are learned parameters with no text content (E5).

**WHY IT WAS NECESSARY:** The project explored whether language describing the tumour regions can guide segmentation. But the dataset has **no per-patient reports**. Any gain from adding a module could come from the text **or** simply from the extra parameters. A scientific control was needed to tell those apart.

**CHOSEN APPROACH:** `TextSpatialAttention` in `src/attention/text_spatial.py`: project text (768 dims) to the feature width; queries from image tokens, keys and values from text tokens; 8-head attention via SDPA; output added through `tanh(gate) * ...` with gates initialised at 0.1 so the module starts close to "do nothing" but still receives gradient. Text tokens (E4) are 98 frozen BiomedBERT embeddings of three fixed region definitions; E5 uses 98 learnable tokens of the same shape. After training, `evaluate.py` measures how predictions change when E4's tokens are zeroed, shuffled or randomised.

**ALTERNATIVE 1:** FiLM conditioning (text produces per-channel scale and shift). *Pros:* very cheap. *Cons:* only global modulation, no spatial attention.

**ALTERNATIVE 2:** No control — just compare E4 to the plain model E3. *Pros:* one fewer experiment. *Cons:* any difference mixes "text content" with "extra capacity"; the conclusion would be unsupported.

**WHY THE CHOSEN APPROACH WON:** The control made the result interpretable. Result: E4 was **significantly worse** than E5 (−0.015 mean Dice) and E3 (−0.015), and the text sensitivity test showed that changing the text altered fewer than 0.5% of whole-tumour voxels. The model had learned to ignore constant text. That is an honest negative result, and the expected one: the same three sentences for every patient carry no patient information.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** With real paired reports (e.g. TextBraTS on BraTS 2020), keep the same module and control but with per-patient text.

**AT MILLIONS OF USERS:** Not relevant for the deployed model (E3 has no text). A text-conditioned product would need real report data, validation per report style, and safeguards against misleading text.

**INTERVIEW QUESTION:** "Your text attention didn't help. Isn't that a failure?"

**INTERVIEW ANSWER:** "It's a negative result, and I designed the experiment so I could trust it. I compared against an identical module with learned tokens, so I could separate the text from the extra capacity. The text version was significantly worse than both the control and the plain model, and when I zeroed or shuffled the text, under half a percent of voxels changed — the model learned to ignore it. That makes sense: the text was the same three definitions for every patient. To test the idea properly you need patient-specific reports, which this dataset doesn't have. So I deployed the model without it."

### Decision 16: The evaluation protocol — original grid, per patient, BraTS conventions, fixed threshold, paired bootstrap

**DECISION:** Report metrics per patient in 3D, in the original 240 x 240 x 155 grid read from the raw NIfTI labels; macro-average over patients; use the BraTS empty-mask convention; use a fixed 0.5 threshold; and test differences between experiments with a paired bootstrap over patients (10,000 resamples).

**WHY IT WAS NECESSARY:** Evaluation choices can easily inflate numbers: computing on the crop, averaging over slices, tuning thresholds on test data, or ignoring empty cases. And with one training run per model and 72 test patients, small differences may be noise.

**CHOSEN APPROACH:**
- `scripts/evaluate.py` reads the raw image and label for each patient, runs the full `Predictor` (including uncrop and hierarchy), and calls `case_metrics`.
- `src/evaluation/metrics.py`: Dice, IoU, precision, recall, specificity and HD95 (95th percentile of symmetric surface distances, surfaces via 6-connected erosion, distances in mm); empty GT and empty prediction = Dice 1, HD95 0; exactly one empty = Dice 0, HD95 373.13 mm (the volume diagonal); macro mean, std and median plus pooled micro Dice.
- `scripts/paired_stats.py`: resample the same patients for both models, compute the difference of means each time, report the 95% interval; "significant" only if the interval excludes 0.

**ALTERNATIVE 1:** Slice-level or pooled-voxel Dice only. *Pros:* easy. *Cons:* big tumours dominate; not how BraTS reports.

**ALTERNATIVE 2:** A paired t-test or Wilcoxon test. *Pros:* classic. *Cons:* Dice distributions are skewed and bounded; the bootstrap makes fewer assumptions and directly gives an interval.

**WHY THE CHOSEN APPROACH WON:** It matches BraTS practice, is honest about uncertainty, and prevented over-claiming: the bootstrap showed that the Swin and Dice-Focal improvements were not significant, while the TSA degradation was.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** For leaderboard numbers, the official BraTS evaluation server. For seed variance, multiple training runs per model.

**AT MILLIONS OF USERS:** Continuous evaluation: monitored metrics on newly labelled cases, per site and subgroup, with alerting on drift.

**INTERVIEW QUESTION:** "Why do your ET HD95 means look so bad (about 25 mm) when the median is 2.4 mm?"

**INTERVIEW ANSWER:** "Because of the BraTS convention for empty masks. Three test patients have no enhancing tumour. If the model predicts even a few ET voxels there, or misses ET entirely in a case that has it, that case gets 373 millimetres — the diagonal of the volume. One such case among 72 adds about 5 millimetres to the mean. The median of 2.4 millimetres shows the typical boundary error. I report both, and I kept the convention rather than dropping those cases, because dropping them would make the numbers look better than they are."
