# Part 7 — Engineering Decisions and Trade-offs

This is the part interviewers care about most. Anyone can list technologies; an engineer can explain **why** each choice was made, what else was possible, and when the other option would win.

Every decision below is taken from the actual code. Each follows the same structure, so you can practise answering any of them out loud. The "AT MILLIONS OF USERS" line answers the common follow-up "what would you change at scale?".

## 7.1 Data decisions

### Decision 1: Use the MSD Task01 dataset instead of official BraTS

**DECISION:** Train and evaluate on the Medical Segmentation Decathlon (MSD) Task01_BrainTumour dataset — 484 labelled patients derived from BraTS 2016/2017 — instead of the official BraTS 2020/2021/2023 releases.

**WHY IT WAS NECESSARY:** You need real, expert-labelled multimodal MRI to train a segmentation model. The official BraTS releases require personal registration (Synapse/CBICA accounts) and acceptance of a data-use agreement. A project must never bypass access controls or use unofficial mirrors, so the data had to be both genuinely open and legally redistributable.

**CHOSEN APPROACH:** MSD Task01 is hosted publicly (AWS open data), licensed CC-BY-SA 4.0, and contains the same four modalities and tumour sub-regions. The 7,608,266,240-byte tar was downloaded and verified against its S3 multipart ETag (`scripts/verify_download.py`). Its labels differ from BraTS (1 edema, 2 non-enhancing, 3 enhancing), so `src/data/labels.py` maps them to the BraTS convention, and `prepare_data.py` asserts per case that the region voxel counts are identical before and after mapping. The loaders also accept BraTS-style separate files, so official BraTS can be dropped in later.

**ALTERNATIVE 1:** Register for official BraTS 2021 (1,251 cases). *Pros:* more data, leaderboard-comparable numbers, newer annotations. *Cons:* needs personal registration and agreement acceptance that only the data owner can do; licence restrictions on redistribution.

**ALTERNATIVE 2:** Use a smaller or synthetic dataset. *Pros:* instant. *Cons:* synthetic MRI presented as real data is dishonest, and the results would be meaningless.

**WHY THE CHOSEN APPROACH WON:** It was the only option that was real, large enough, openly licensed and obtainable without bypassing any access control. The label mapping is a small, fully tested piece of code.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** For a publication or a benchmark claim, use official BraTS (and its validation server) so numbers are comparable. For text-guided segmentation, BraTS 2020 with the TextBraTS paired reports.

**AT MILLIONS OF USERS:** Data choice becomes about generalisation: train on multi-centre data (BraTS 2021+, external sets such as UCSF-PDGM), track dataset versions, and monitor for distribution shift from new scanners.

**INTERVIEW QUESTION:** "Why didn't you use the real BraTS dataset?"

**INTERVIEW ANSWER:** "Official BraTS needs individual registration and a data-use agreement, and I wasn't going to use unofficial copies. MSD Task01 is the same BraTS 2016/17 data, redistributed openly under CC-BY-SA, with 484 labelled cases and all four modalities. The catch is a different label convention, so I wrote a mapping to BraTS labels and assert per patient that region sizes don't change. The trade-off is that my numbers aren't comparable to the BraTS leaderboard, and I say that explicitly."

### Decision 2: Patient-level split with a fixed seed and a disjointness assertion

**DECISION:** Split the 484 patients — not slices — into 70/15/15 train/validation/test (339/73/72) with seed 42, save it to `configs/split.json`, and assert at every load that no patient appears in two splits.

**WHY IT WAS NECESSARY:** The model is trained on 2D slices. Neighbouring slices of the same patient look almost identical. If slices were shuffled into splits, the test set would contain near-copies of training slices, and the test score would be falsely high. This is called **data leakage**.

**CHOSEN APPROACH:** `patient_split` in `src/data/split.py` sorts the case ids (so the result does not depend on file order), shuffles them with `random.Random(42)`, cuts them by ratio, and calls `assert_disjoint`. `load_split` asserts disjointness again every time the split is read. A test checks reproducibility and the exact sizes 339 and 73.

**ALTERNATIVE 1:** Random slice-level split. *Pros:* trivial. *Cons:* leakage; inflated, meaningless scores.

**ALTERNATIVE 2:** K-fold cross-validation over patients (e.g. 5 folds). *Pros:* uses all data for evaluation, gives variance estimates. *Cons:* 5x the training time — not affordable for five experiments on a laptop GPU.

**WHY THE CHOSEN APPROACH WON:** It removes leakage completely, is reproducible, and is cheap. The test set (72 patients) was used only for final reporting, never for choosing a model.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** With more compute or for a paper, patient-level k-fold (or repeated runs with several seeds) to get confidence intervals over training randomness, not just over test patients.

**AT MILLIONS OF USERS:** Splits by *site* or *scanner*, not just patient, to measure how the model handles hospitals it has never seen; plus a frozen, versioned external test set.

**INTERVIEW QUESTION:** "How do you know your test score isn't inflated?"

**INTERVIEW ANSWER:** "The split is at patient level, so no slice of a test patient was ever seen in training. It's seeded and saved to a file, and the code asserts the three sets are disjoint every time it loads them. Model selection used only the validation split; the 72 test patients were evaluated once per final model."

### Decision 3: A 2.5D input of 12 channels instead of 2D or 3D

**DECISION:** For each axial slice z, give the network slices z-1, z and z+1 of all four modalities — 12 channels of 192 x 192 — and predict only slice z.

**WHY IT WAS NECESSARY:** Tumours are 3D. A purely 2D model cannot see whether a bright spot continues into the next slice. A full 3D model sees everything but needs far more GPU memory than a 6 GB laptop GPU offers for a transformer encoder.

**CHOSEN APPROACH:** `context_stack` (in `src/data/dataset.py`) and `SliceDataset._sample` build the 12-channel stack, clamping at the edges (slice 0 uses slices 0, 0, 1). `build_model` derives the input channel count from the config: `4 * (2 * context + 1)`. Inference (`predict_slices`) uses exactly the same function.

**ALTERNATIVE 1:** Pure 2D (4 channels). *Pros:* simplest. *Cons:* no through-plane context at all.

**ALTERNATIVE 2:** Full 3D (e.g. Swin-UNETR or nnU-Net 3D with 128³ patches). *Pros:* complete 3D context, state-of-the-art accuracy. *Cons:* memory-hungry, slower training, sliding-window inference; impractical on 6 GB for five experiments.

**WHY THE CHOSEN APPROACH WON:** It adds neighbour context for almost zero extra cost: only the first layer gets more input channels. The measured peak memory was about 1.1–1.2 GB at batch 16, leaving room to train quickly.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** With a 24 GB+ GPU, a 3D model is the stronger choice and is listed in the README's future work.

**AT MILLIONS OF USERS:** Accuracy and robustness matter more than training cost; use a 3D model or an ensemble, served on GPUs with batching.

**INTERVIEW QUESTION:** "Why 2.5D and not 3D?"

**INTERVIEW ANSWER:** "It was a memory/accuracy trade-off. I had a 6 GB GPU and wanted to train five experiments. Stacking the neighbouring slices gives the network some 3D context — it can tell a vessel from a tumour that continues across slices — while memory stays at 2D level, about 1.1 GB per batch of 16. The limitation is only ±1 slice of context and no 3D post-processing; a 3D model is the obvious next step with a bigger GPU."

### Decision 4: A 192 x 192 brain-centred crop with stored offsets

**DECISION:** Crop every slice to 192 x 192 around the brain's bounding box, keep only axial slices that contain brain, store the offsets in `CaseMeta`, and paste predictions back into the original grid with `uncrop`.

**WHY IT WAS NECESSARY:** BraTS images are 240 x 240, but much of that is empty background. Computing on empty pixels wastes memory and time. Also, the Swin encoder needs an input size that divides cleanly: patch size 4 gives 48 x 48 tokens, then 24, 12 and 6, all divisible by the window size 6. 240/4 = 60, then 30, 15 — 15 is not divisible by 6.

**CHOSEN APPROACH:** `preprocess_case` computes the brain mask, centres a 192 x 192 window on its bounding box (`_crop_offset`, clipped to stay inside the image), pads if necessary, and records `y0`, `x0`, `z_min`, `z_max`. `prepare_data.py` counts tumour voxels lost by the crop for every patient: 0 on all 484. `uncrop` reverses it exactly, and a test checks that `uncrop(crop(label)) == label`.

**ALTERNATIVE 1:** Resize 240 to 192 (or 256). *Pros:* no offsets to track. *Cons:* interpolation blurs labels and changes voxel size, so metrics in millimetres are no longer exact.

**ALTERNATIVE 2:** Pad 240 to 288 (divisible by 4 x 6 x 8). *Pros:* no information lost, no crop logic. *Cons:* 2.25x more pixels than 192², slower and more memory for nothing.

**WHY THE CHOSEN APPROACH WON:** It is 36% fewer pixels than 240², loses no tumour, keeps the 1 mm voxel size, and fits the window size. Because offsets are stored, evaluation can happen in the original grid.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** For data with variable sizes or larger heads, a sliding-window approach or adaptive padding would be safer than a fixed crop.

**AT MILLIONS OF USERS:** Add a guard that flags any case where the brain does not fit in 192 x 192 (currently the code pads/clips silently) and route it to sliding-window inference.

**INTERVIEW QUESTION:** "Doesn't cropping risk cutting off tumour?"

**INTERVIEW ANSWER:** "I measured it. The preprocessing script counts tumour voxels lost by the crop for every patient, and it was zero for all 484. The crop is centred on the brain's bounding box, the offsets are saved, and predictions are pasted back into the original 240 by 240 by 155 grid, so the metrics are computed on the real geometry. 192 also had to be divisible all the way down by the Swin window size of 6."

### Decision 5: Brain-masked z-score normalisation with clipping

**DECISION:** Normalise each modality separately using the mean and standard deviation of brain voxels only, clip to [-5, 5], and set the background to 0.

**WHY IT WAS NECESSARY:** MRI intensities have no fixed unit; the same tissue can be 300 on one scanner and 1,500 on another. Networks train best when inputs have a consistent scale. The background (exactly 0 in skull-stripped data) covers a large part of the image; including it would drag the mean down and squash brain contrast.

**CHOSEN APPROACH:** `normalize` in `src/data/preprocess.py`: brain = voxels non-zero in any modality; `(v - mu) / sd` with brain statistics; `np.clip(..., -5, 5)`; background set to 0. Guard: if `sd < 1e-6`, use 1. A test checks brain mean ≈ 0 and std ≈ 1. Background stays exactly 0 so the augmentation can recognise it (intensity changes apply only where `x != 0`).

**ALTERNATIVE 1:** Min-max scaling to [0, 1]. *Pros:* simple. *Cons:* one very bright outlier voxel compresses everything else.

**ALTERNATIVE 2:** Histogram matching or percentile (e.g. 0.5–99.5%) normalisation. *Pros:* more robust across scanners. *Cons:* more complex; needs a reference histogram.

**WHY THE CHOSEN APPROACH WON:** It is the standard for BraTS-type data, robust enough, cheap, and clipping limits outliers to ±5 standard deviations.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** For multi-centre data with strong scanner differences, percentile normalisation or bias-field correction (N4) beforehand.

**AT MILLIONS OF USERS:** Add input quality checks (intensity statistics outside the training range raise a warning) to detect unusual scanners.

**INTERVIEW QUESTION:** "Why compute statistics only inside the brain?"

**INTERVIEW ANSWER:** "Because the background is exactly zero and can be a large part of each image. If you include it, the mean and standard deviation describe 'brain plus empty space', which depends on head size rather than tissue. Using brain voxels only gives each modality zero mean and unit variance over tissue, and keeping the background at exactly zero lets later steps, like augmentation, tell brain from background."

### Decision 6: A float16 `.npy` cache read with seek+read

**DECISION:** Preprocess every patient once into float16 `.npy` files (`data_cache/<case>/image.npy`, ~21 GB total) and, during training, read only the needed slices with a manual file seek and read rather than memory mapping or loading everything into RAM.

**WHY IT WAS NECESSARY:** Preprocessing (loading gzip NIfTI, normalising, cropping) takes seconds per patient — far too slow to repeat for every training sample. But the preprocessed data is ~21 GB even in float16, more than the 16 GB of RAM. The first approach, `np.memmap`, worked but on Windows its pages counted towards the process's memory, which grew to ~10 GB over a long run and led to the process being killed for low memory.

**CHOSEN APPROACH:** `prepare_data.py` writes float16 images and uint8 labels. `SliceDataset._header` reads each file's `.npy` header once (shape, dtype, data offset) using NumPy's public `read_array_header_1_0/2_0`. `_read_slices` then computes the byte offset of slice z, does `f.seek(offset)` and `f.read(n_bytes)`, and wraps the bytes with `np.frombuffer`. Data is cached by the OS file cache, not the process. A test confirms seek+read equals a full load.

**ALTERNATIVE 1:** `np.memmap` / `np.load(mmap_mode="r")`. *Pros:* one line. *Cons:* on Windows the mapped pages grew the working set until the memory pressure killed long runs.

**ALTERNATIVE 2:** Load everything into RAM, or use HDF5/Zarr. *Pros:* fastest random access (RAM) or chunked compressed storage (Zarr). *Cons:* RAM does not fit 21 GB; HDF5/Zarr add a dependency and complexity.

**WHY THE CHOSEN APPROACH WON:** It kept memory flat over multi-hour runs on a 16 GB laptop, with no new dependency, and reads exactly three slices' worth of bytes per sample.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** On Linux servers with plenty of RAM, memmap is fine. For cloud training from object storage, Zarr or WebDataset shards.

**AT MILLIONS OF USERS:** Training scale-up means data in sharded formats on object storage, streamed to many GPUs.

**INTERVIEW QUESTION:** "Why not just use memory-mapped files?"

**INTERVIEW ANSWER:** "I did at first. On Windows, memory-mapped pages were charged to the training process, and over a few hours it grew by about 10 gigabytes until the process got killed. Reading the .npy header once and then seeking to the exact byte offset for the three slices I need keeps those pages in the OS file cache instead. Memory stayed flat, and there's a unit test proving the result is identical to a full load."

### Decision 7: Tumour oversampling — 6,000 slices per epoch, 60% with tumour

**DECISION:** Each epoch draws a fresh random set of 6,000 training slices, 60% of which contain tumour, instead of looping over all slices.

**WHY IT WAS NECESSARY:** Most slices of a brain contain no tumour. If you train on all slices equally, the model sees mostly "no tumour" examples and learns to predict background. This is **class imbalance** at the slice level.

**CHOSEN APPROACH:** `prepare_data.py` records per-slice tumour flags in `index.json`. `SliceDataset.resample` draws `int(6000 * 0.6)` indices from tumour slices and the rest from empty slices, with replacement, using a seeded generator whose state is saved in checkpoints, then shuffles. `TumorOversampler` / `ThreadedBatchLoader` iterate those indices.

**ALTERNATIVE 1:** Train on every slice each epoch. *Pros:* sees all data. *Cons:* imbalance; very long epochs.

**ALTERNATIVE 2:** Only use tumour slices. *Pros:* maximal focus. *Cons:* the model never learns what healthy slices look like and produces false positives.

**WHY THE CHOSEN APPROACH WON:** It balances the classes while still showing 40% healthy slices, and gives short, fixed-length epochs (6,000 slices = 375 batches of 16 = about 188 optimiser steps with gradient accumulation of 2) so validation and early stopping run often.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** With patch-based 3D training, use foreground-centred patch sampling (as nnU-Net does).

**AT MILLIONS OF USERS:** Not a serving concern; for training at scale, keep the same idea with distributed samplers.

**INTERVIEW QUESTION:** "How did you deal with class imbalance?"

**INTERVIEW ANSWER:** "At two levels. At the slice level, I sample 6,000 slices per epoch with 60% containing tumour, so the model isn't drowned in empty slices. At the pixel level, tumour is only about 1% of voxels, so I use Dice, which measures overlap and ignores the size of the background, plus a focal term that down-weights easy background pixels."

### Decision 8: A hybrid Swin encoder written from scratch with a CNN stem and decoder

**DECISION:** Build the main model as a **Swin Transformer encoder implemented from scratch** (reduced Swin-T: embedding 48, depths 2-2-2-2, heads 3-6-12-24, window 6, no pretraining) with **convolutional stem skips** at full and half resolution and a **U-Net-style convolutional decoder**. Compare it against a plain 2.5D U-Net (E1).

**WHY IT WAS NECESSARY:** U-Nets are strong but see mostly local neighbourhoods. Transformers use self-attention, which can relate distant parts of the image. The project's goal was to test whether a transformer encoder helps, with a fair baseline, and to understand the mechanism by implementing it.

**CHOSEN APPROACH:** `src/models/swin.py` implements patch embedding, window attention with a learned relative position bias, cyclic shifting with an attention mask (`_shift_mask`), patch merging, stochastic depth, and uses PyTorch's SDPA kernel. The shift is disabled on the last stage where one window covers the whole 6 x 6 map. `src/models/swin_unet.py` adds `stem0` (24 channels at 192²) and `stem1` (32 at 96²) because the Swin encoder starts at 1/4 resolution, and fine boundaries need full-resolution features. The decoder upsamples with transposed convolutions and fuses skips with residual `ConvBlock`s. The total is 7.013 M parameters versus the U-Net's 8.117 M, so capacity is comparable.

**ALTERNATIVE 1:** Plain U-Net only. *Pros:* simple, strong, fast. *Cons:* no test of attention.

**ALTERNATIVE 2:** Use a library model (MONAI Swin-UNETR, or nnU-Net). *Pros:* proven implementations, often better accuracy, nnU-Net self-configures. *Cons:* less learning; Swin-UNETR is 3D and heavy; nnU-Net is a full framework rather than a component you can modify.

**WHY THE CHOSEN APPROACH WON:** It fits a 6 GB GPU, matches the baseline's size for a fair comparison, and every part is tested (window round-trip, feature-pyramid shapes, shift settings, mask correctness, gradient flow).

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** For best accuracy in production, nnU-Net or a pretrained 3D Swin-UNETR, possibly ensembled.

**AT MILLIONS OF USERS:** Choose the model by accuracy, robustness and latency on a validation set from many sites; export it (TorchScript/ONNX/TensorRT) for fast serving.

**INTERVIEW QUESTION:** "Did the transformer actually help?"

**INTERVIEW ANSWER:** "Honestly, not conclusively. With the same loss, Swin-UNet versus U-Net was +0.002 mean Dice, not significant. With Dice-Focal it was +0.009 and the confidence interval just touched zero, and whole-tumour HD95 dropped from 8.9 to 5.0 millimetres. So the boundaries look better, but with 72 test patients and one seed per model I can't claim a significant Dice gain. I'd want multiple seeds or a 3D version before saying the transformer wins."
