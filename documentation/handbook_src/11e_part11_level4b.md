### Q93. What does `validate_cases` compute during training, and how does it differ from final evaluation?

**Answer:** For each of the 25 fixed validation patients, `validate_cases`:
1. loads the cached float16 cropped volume and segmentation;
2. runs `predict_slices` with batch 32;
3. thresholds the output at 0.5;
4. computes per-patient 3D metrics, without HD95 by default;
5. aggregates the results.

It differs from the final evaluation in four ways:
- it uses the **cropped cache**, not the original grid;
- it applies **no hierarchy enforcement**;
- it covers **25 patients, not 73**;
- it skips **HD95**.

Final numbers come from `scripts/evaluate.py`: raw NIfTI files, original grid, all patients, HD95 included.

**Reasoning:** This shows you understand the difference between monitoring and reporting.

**Concept:** A *proxy metric* is a cheaper approximation used for decisions during training. Here it is used to pick the best epoch.

**Project example:**
- The comment "The final reported test metrics are computed in the original grid by scripts/evaluate.py".
- E3's 25-patient monitor best was 0.871; the full validation split gave 0.826.

**Likely follow-ups:**
- *Why is the 25-patient number higher?* Different patients and no hierarchy step. Also, selecting the maximum over epochs makes it optimistic.
- *Does the validation loss matter?* It is logged (`_val_loss` on 512 sampled slices) but not used for decisions.

**Say it like this:** "During training I compute per-patient Dice on 25 fixed validation patients from the cropped cache. That's fast and good enough to choose the best epoch. The numbers I report come from a separate script that runs the full pipeline on the original-grid files for all 73 validation and 72 test patients."

### Q94. How is HD95 implemented in `metrics.py`?

**Answer:** The function handles the edge cases first, then measures surface distances:
1. If both masks are empty, return 0. If exactly one is empty, return 373.13 mm.
2. Crop both masks to their joint bounding box with a small margin, for speed.
3. Compute each surface as `mask XOR binary_erosion(mask)`, using 6-connectivity.
4. Compute Euclidean distance transforms of the complement of each surface, with `sampling=spacing` so distances are in millimetres.
5. Collect the distances from prediction-surface voxels to the GT surface, and from GT-surface voxels to the prediction surface.
6. Concatenate both sets and return the 95th percentile.

**Reasoning:** Explain the symmetric pooling and the use of spacing.

**Concept:** A *distance transform* gives, for every voxel, the distance to the nearest "zero" voxel. Here the zeros are the surface voxels.

**Project example:** `test_hd95_shift`: a cube shifted by 3 voxels gives an HD95 of about 3. With a spacing of (2, 1, 1), it doubles.

**Likely follow-ups:**
- *Why crop first?* Distance transforms over 8.9 M voxels are slow. The bounding box is tiny by comparison.
- *Is this identical to medpy?* It follows medpy's definition: pooled symmetric distances, 95th percentile.

**Say it like this:** "I extract each mask's surface by subtracting its erosion, run a distance transform with the real voxel spacing, and collect distances from each surface to the other in both directions. HD95 is the 95th percentile of that pool. Empty cases follow the BraTS convention, and cropping to the bounding box keeps it fast."

### Q95. How does `region_metrics` handle empty masks?

**Answer:** If both the ground truth and the prediction are empty, Dice, IoU, precision and recall are all set to 1, and HD95 is 0. If exactly one is empty, Dice and IoU are 0 (by the formula) and HD95 is 373.13 mm. Precision with no predicted voxels is 0 if the ground truth exists. Recall with an empty ground truth is 1 only if the prediction is also empty. Specificity defaults to 1 when TN + FP = 0.

**Reasoning:** The BraTS convention avoids division by zero and still rewards correctly predicting "nothing".

**Concept:** A *metric convention for undefined cases* must be stated explicitly, or results can't be compared between papers.

**Project example:** `test_empty_handling`. Three test patients have no ET; their ET score is 1 or 0 depending on whether the model also predicted nothing.

**Likely follow-ups:**
- *How does this affect the means?* A single false-positive blob on an ET-free patient costs a whole 1.0 of Dice for that patient.
- *Is it documented?* Yes, in the `metrics.py` docstring and in `evaluate.py`'s `protocol` field.

**Say it like this:** "Both empty counts as perfect: Dice 1, distance 0. One empty counts as a total miss: Dice 0, distance equal to the volume diagonal, 373 mm. That's the BraTS convention, and it's why the ET HD95 mean is inflated compared with the median."

### Q96. What does `aggregate` return?

**Answer:** For each region it returns:
- the mean, standard deviation and median over patients for Dice, IoU, precision, recall, sensitivity, specificity and HD95 (the macro statistics);
- `micro_dice`, computed from the TP, FP and FN summed over all patients;
- `n_cases`;
- `n_empty_gt`.

It also returns a top-level `mean_dice`, the average of the three regions' mean Dice. That is the number used for model selection.

**Reasoning:** Know where the headline number comes from.

**Concept:** *Macro vs micro averaging.* The macro average treats every patient equally. The micro average is dominated by large tumours.

**Project example:** `test_aggregate` checks that a perfect case plus a fully missed case gives a macro Dice of 0.5 and `n_empty_gt = 1`. E3 test WT: macro 0.903, micro 0.923.

**Likely follow-ups:**
- *Why is the standard deviation useful?* It shows the spread. E3's WT Dice SD is about 0.08, and a few hard cases pull the mean down.
- *Is the median reported?* Yes. The ET median Dice is 0.83, versus a mean of 0.75.

**Say it like this:** "For each region it gives the per-patient mean, SD and median of every metric, plus a pooled micro Dice and counts. The selection number is the average of the three regions' mean Dice."

### Q97. Walk through `Predictor.predict`.

**Answer:**
1. `preprocess_case` produces the image (Zk, 4, 192, 192) and its metadata. The time is recorded as `preprocess_s`.
2. `predict_slices` runs in batches of 16 slices. For each batch it builds the 12-channel context stacks, runs the model under bf16 autocast if on CUDA, and applies a sigmoid. Output probabilities are (3, Zk, 192, 192). The time is recorded as `inference_s`.
3. `uncrop` returns the probabilities to (3, X, Y, Z).
4. Threshold at `> 0.5`.
5. `regions_to_brats`, then `brats_to_regions`, to enforce nesting.
6. Return the metadata, probabilities, regions, label map and timing.

**Reasoning:** This is the central inference function, so know its outputs.

**Concept:** *Inference mode:* `@torch.no_grad()` plus `model.eval()` turn off gradient tracking and drop-path.

**Project example:** `src/inference/predictor.py`. The UI shows "model inference X s" using `timing.inference_s`.

**Likely follow-ups:**
- *Where is TTA?* `predict_slices(tta_flip=True)` averages with a horizontally flipped prediction. It is off by default.
- *How much memory does `probs` use?* 3 × 240 × 240 × 155 float32, about 107 MB.

**Say it like this:** "Preprocess, then predict slices in batches of sixteen with the three-slice context under bf16, then sigmoid, paste back into the original grid, threshold at a half, and enforce nesting. It returns probabilities, nested masks, a label map, metadata and timings for each stage."

### Q98. How does `InferenceService.run` use its lock, and what is outside the lock?

**Answer:** Only `self.predictor.predict(...)` runs inside `with self._lock`. Everything else runs outside it:
- label conversion and validation, before the lock;
- metrics, the brain mask, the uint8 view volumes, saving the arrays and NIfTI, building the report, writing the JSON files and pruning, all after the lock.

So two concurrent requests take turns on the GPU, but can overlap their CPU-side work.

**Reasoning:** Explain why the lock is scoped narrowly: hold it as briefly as possible.

**Concept:** A *critical section* is code that only one thread may run at a time. Keeping it small improves concurrency.

**Project example:** `self._lock = threading.Lock()  # one GPU inference at a time` in `backend/app/service.py`.

**Likely follow-ups:**
- *Why is a lock needed at all if there is one worker?* FastAPI's thread pool can run several `service.run` calls at once, which could overload GPU memory.
- *Are the result files written safely between threads?* Each request has its own UUID folder, so there is no shared file.

**Say it like this:** "The lock wraps only the model call, so two requests never run on the GPU together. Label handling, metrics, report building and file writing happen outside it, so concurrent requests overlap on the CPU, and each writes to its own UUID folder."

### Q99. List every check in `_save_upload`.

**Answer:**
1. The filename must end with `.nii` or `.nii.gz`. Otherwise: 400.
2. The server chooses the file name: `{field}{ext}` inside a fresh temporary directory. The user's filename never becomes a path.
3. The file is streamed in 1 MiB chunks. Once the total passes `MAX_UPLOAD_MB` (200 by default): 413.
4. For `.nii.gz`, the first two bytes must be the gzip magic `1f 8b`. Otherwise: 400.
5. Decompress the first 4 bytes. A corrupt gzip stream (`OSError`) gives 400.
6. Those 4 bytes, read as little-endian or big-endian, must equal 348 or 540: the NIfTI-1 or NIfTI-2 header size. Otherwise: 400 "not a valid NIfTI file".

**Reasoning:** Layered validation, from cheapest to deepest.

**Concept:** *Defence in depth* for uploads: check the extension, size and magic bytes, then let the real parser (nibabel) do its own validation.

**Project example:** `test_wrong_extension_rejected`, `test_upload_limit` (with a 5 MB limit in tests), `test_non_nifti_content_rejected`.

**Likely follow-ups:**
- *Is the temporary directory cleaned up?* Yes, in the `finally: shutil.rmtree(tmp)` block.
- *Is gzip-bomb decompression limited?* Only partly. The upload size is capped, but nibabel later decompresses the whole file. [[PROPOSED]] Limit the decompressed size or the header-declared dimensions.

**Say it like this:** "Extension check, a server-chosen filename, streamed with a size cap, a gzip magic check, then I decompress just four bytes and confirm the NIfTI header-size field is 348 or 540. Only then does nibabel parse it, and the temp folder is always deleted afterwards."

### Q100. What is `valid_id` for?

**Answer:** It checks that a prediction ID is exactly 32 lowercase hex characters, the format of `uuid4().hex`, before the ID is ever used to build a filesystem path. This blocks path-traversal attempts such as `../../etc`. Because IDs are random UUIDs, it also means you can only open a result if you know its ID.

**Reasoning:** The ID comes from the URL, which the user controls. Never put untrusted input into a path without validating it.

**Concept:** *Path traversal* means using `..` or absolute paths in user input to reach files outside the intended folder. Whitelisting the format is the strongest defence.

**Project example:** `result_dir` returns None unless `valid_id(pid)`. `test_unknown_and_malformed_ids` sends `..%2f..%2fetc` and expects a 404.

**Likely follow-ups:**
- *Do the sample names have a similar check?* `predict_sample` only accepts names that appear in `service.samples()`, which is a whitelist.
- *Is a UUID an access control?* It is a capability URL: hard to guess, but anyone with the link has access. It is not real authentication.

**Say it like this:** "Every prediction ID from the URL must be exactly 32 hex characters before I touch the filesystem with it, so traversal tricks like dot-dot-slash simply 404. There's a test for exactly that."

### Q101. How does `slice_png` work, and what is special about the label PNGs?

**Answer:**
1. Find the result folder.
2. For a modality layer, load `view.npy` with `mmap_mode="r"` and select that modality. For `pred` or `gt`, load the label array.
3. `_slice` checks the index range (a bad index raises `IndexError`, which becomes 416), takes the slice along the chosen axis, and rotates it 90° for display orientation.
4. Encode the slice as an 8-bit grayscale PNG with PIL.

Label PNGs store the raw label values 0/1/2/4 as gray levels. They look almost black to the eye, but they carry exact class information that the frontend colours in.

**Reasoning:** This is the data-encoding contract between backend and frontend.

**Concept:** *Lossless encoding of categorical data.* PNG is lossless, so the label values survive exactly. JPEG would corrupt them.

**Project example:** `Image.fromarray(..., mode="L")`; `colorize()` in `SliceViewer.tsx`; `test_predict_full_flow` checks the PNG magic bytes and the 416 response.

**Likely follow-ups:**
- *Why memory-map here?* Only one slice of a 4 × 240 × 240 × 155 array is needed, so a memmap avoids loading about 36 MB per request.
- *Is the rotation consistent with the mesh orientation?* The 2D view is rotated only for display; the mesh uses the raw voxel axes.

**Say it like this:** "It memory-maps the stored volume, cuts one slice along the requested axis, rotates it for display and encodes it as a grayscale PNG. For label layers the pixel values are the actual labels 0, 1, 2 and 4, losslessly, and the browser colours them."

### Q102. How are meshes computed and cached?

**Answer:** `InferenceService.meshes(pid, source)` works like this:
1. If `mesh_<source>.json` exists, return it.
2. Otherwise load `pred.npy` or `gt.npy` and convert it to the three regions.
3. For each region, call `region_mesh`:
   - return None if the region has fewer than 10 voxels;
   - Gaussian-smooth the mask (σ = 0.8) and pad it by one voxel;
   - run marching cubes at level 0.5 with the voxel spacing and `step_size = 2`;
   - if there are more than 60,000 faces, increase the step until it does not, up to a step of 6;
   - subtract the padding offset and round the vertices to 0.1.
4. Save the JSON and return it.

**Reasoning:** Explain the lazy computation and the face budget.

**Concept:**
- *Marching cubes* turns a 3D scalar field into a triangle surface at an iso-level.
- *Cache-aside:* compute the value on a miss, store it, and serve it on later hits.

**Project example:** `region_mesh` in `src/inference/visualize.py`; the Mesh3D panel shows each region's `n_faces`.

**Likely follow-ups:**
- *Why smooth first?* Binary masks give blocky "staircase" surfaces. Light smoothing looks better without moving the surface much.
- *Why cap the number of faces?* To bound the JSON size and the browser's WebGL memory.

**Say it like this:** "Meshes are computed on first request and cached as JSON next to the result. Each region is lightly smoothed, then marching cubes runs at real voxel spacing, with a coarser step if it would exceed 60,000 faces, so the browser stays responsive."

### Q103. How does `build_report` decide the "side" statement?

**Answer:** `side_of_midline` finds the brain mask's extent along axis 0 and takes its midpoint. It compares the whole-tumour centroid's axis-0 coordinate to that midpoint:
- if the offset is under 5 voxels, it reports "near the midline";
- otherwise it names the direction using the image's axis code: the letter for an increasing index (e.g. 'L'), or its opposite if the offset is negative.

The report always adds "image-geometry statement, not anatomical localisation". The reason: MSD headers have identity affines, so the anatomical left/right cannot be trusted.

**Reasoning:** This shows care not to overclaim from metadata.

**Concept:** *Orientation codes* (RAS, LPS, etc.) describe which anatomical direction each array axis points to, derived from the affine. `nib.aff2axcodes` computes them.

**Project example:** `side_of_midline` in `src/reporting/report.py`. The BRATS_004 report said "offset 32 voxels ... towards the 'L' direction of axis 0".

**Likely follow-ups:**
- *Could it be anatomical with correct headers?* Yes, if the affines were trusted and validated. [[PROPOSED]]
- *Why 5 voxels?* An arbitrary small tolerance, 5 mm at 1 mm spacing.

**Say it like this:** "It compares the tumour's centroid with the centre of the brain mask along the first axis and names the direction from the image's axis codes. Because MSD headers don't carry real orientation, the report explicitly says it's an image-geometry statement, not anatomy."

### Q104. How does `evaluate.py` test whether the TSA model actually uses the text?

**Answer:** For each test patient with a TSA model, it reruns inference with the text tokens replaced in three ways:
- all zeros;
- a random permutation of the same tokens;
- random vectors with the same standard deviation.

It uses a `_TextOverride` wrapper that passes `text_override` to the model. For each variant it records:
- the fraction of voxels that changed, relative to the WT size;
- the mean absolute change in probability;
- the Dice per region.

Result for E4: under 0.5% of voxels changed, and Dice moved by at most 0.0002. The model ignores the text.

**Reasoning:** A functional test of dependence, rather than trusting attention maps.

**Concept:** An *input ablation / sensitivity analysis*: if destroying an input doesn't change the output, the model doesn't use that input.

**Project example:** `variants = {"zero_tokens": ..., "shuffled_tokens": ..., "random_tokens": ...}` in `scripts/evaluate.py`; the output file is `text_sensitivity_test.json`.

**Likely follow-ups:**
- *Why does the TSA still change results versus E3?* The extra capacity and a different training trajectory. E5 shows capacity alone doesn't help either.
- *What do the gate values show?* They are logged per epoch in `train_log.jsonl` as `tsa_gates`.

**Say it like this:** "I re-ran the text model with the text replaced by zeros, shuffled tokens or random vectors. Predictions barely changed, under half a percent of tumour voxels, so the model had learned to ignore the text. That's a direct functional test rather than an interpretation of attention maps."

### Q105. How does `paired_stats.py` compute significance?

**Answer:**
1. Load the per-patient Dice for every experiment, and assert that the case order is identical across them.
2. Draw a 10,000 × 72 matrix of random patient indices with replacement (seed 0).
3. For each pair of experiments and each region, compute the per-patient differences `diff = A − B`, then the mean difference on each resample: `diff[idx].mean(1)`.
4. Report the observed mean difference, the 95% percentile confidence interval, `p_a_not_better` (the fraction of resamples with a difference ≤ 0), and "significant" if the CI excludes 0.

**Reasoning:** "Paired" means both models are scored on the same patients, so patient difficulty cancels out.

**Concept:** *Bootstrap:* estimate the uncertainty of a statistic by resampling the data with replacement. Resampling *patients* respects the unit of analysis.

**Project example:** `artifacts/results/paired_bootstrap_test.md`. E3 − E4 mean: +0.0145, CI [+0.0050, +0.0229], significant.

**Likely follow-ups:**
- *Multiple comparisons?* 40 comparisons without correction, so treat borderline results cautiously.
- *What about seed-to-seed variance?* It isn't captured: one training run per experiment.

**Say it like this:** "I resample the 72 test patients with replacement 10,000 times and recompute the mean Dice difference between two models each time. Because both models are scored on the same patients, it's a paired test. If the 95% interval excludes zero, I call the difference significant. It doesn't capture training-seed noise, which I'd add with multiple runs."

### Q106. What do the label assertions in `prepare_data.py` guard against?

**Answer:** After converting MSD labels to BraTS labels, `process()` asserts three things:
- the WT voxel count equals the count of MSD labels > 0;
- the TC count equals the count of MSD labels 2 or 3;
- the ET count equals the count of MSD label 3.

It also counts the tumour voxels lost by cropping. That number should be 0, and it was 0 for all 484 cases. These checks catch a wrong label mapping, which would silently train the model on the wrong regions.

**Reasoning:** Label mapping bugs are invisible in loss curves, so assert them.

**Concept:** *Data validation as assertions:* verify invariants at the point of transformation.

**Project example:** `assert reg[0].sum() == (lab_msd > 0).sum(), "WT mismatch"`. The inventory file records `cases_with_crop_loss`.

**Likely follow-ups:**
- *What if one case fails?* The error is recorded in `errors` and processing continues. The inventory lists the failures.
- *Why is MSD's mapping {1:2, 2:1, 3:4}?* MSD numbers edema as 1, while BraTS numbers it 2, and so on.

**Say it like this:** "Right after converting labels, I check that each region's voxel count matches what you'd compute directly from the original MSD labels, and I count tumour voxels lost by cropping. A wrong mapping would quietly train the wrong thing, so it's asserted for every case; all 484 passed with zero crop loss."

### Q107. How does `gpu_augment` apply per-sample randomness on a batch?

**Answer:**
1. **Flips:** for each of the last two spatial dimensions, draw a boolean per sample (p = 0.5). Then `torch.where(f, x.flip(dim), x)`, and the same mask is applied to y.
2. **Intensity:** draw a per-sample mask m (p = 0.5). Draw per-sample, per-modality `scale` in U(0.9, 1.1) and `shift` in U(−0.1, 0.1). Repeat them across the 3 context slices with `.repeat(1, reps)`. Compute `xi = where(x != 0, x*scale + shift, 0)` and return `where(m, xi, x)`.

**Reasoning:** Vectorised randomness: every sample gets its own transform without a Python loop.

**Concept:** *Masked selection with `torch.where`* applies different branches per element. It is the GPU-friendly way to do conditional logic.

**Project example:** `test_gpu_augment_properties`:
- it identifies which flip each sample received from the asymmetric background;
- it checks the target was flipped the same way;
- it fits scale/shift parameters per channel and checks they match across context slices and fall within the allowed ranges.

**Likely follow-ups:**
- *Why not flip the slice axis?* Only in-plane flips are used; the 2.5D order must stay z−1, z, z+1.
- *Is the label augmented for intensity?* No. Intensity changes don't affect the labels.

**Say it like this:** "Every random choice is a per-sample tensor, and `torch.where` picks the flipped or unflipped, scaled or unscaled version. The whole batch is augmented in a few GPU operations with no Python loop. A test reverse-engineers the transforms to make sure image and label got the same flip and parameters stayed in range."

### Q108. Are there any database queries in this project? How does the API fetch a stored result?

**Answer:** There are none. Fetching a result is file I/O:
1. `result_dir(pid)` validates the ID and checks that `results/<pid>/result.json` exists.
2. `result()` does `json.loads(read_text())`.
3. `report()` reads `report.json`, and converts it to Markdown on request.
4. Slices memory-map `.npy` files.
5. The mesh endpoint reads the cached JSON or computes it.

Listing samples is a directory scan: `iterdir()` filtered on folders that contain `image.nii.gz`.

**Reasoning:** Be honest. Then show you understand the equivalent operations and their costs.

**Concept:** A *key-value lookup by primary key* is what a database would do with `SELECT ... WHERE id = ?`. Here the filesystem path is the key.

**Project example:** `InferenceService.result`, `report`, `slice_png` and `samples` in `backend/app/service.py`.

**Likely follow-ups:**
- *What is the lookup complexity?* A single path lookup, effectively constant time; pruning sorts at most about 51 folders by modification time.
- *What breaks with multiple servers?* Each server has its own disk. A shared store would be needed. [[PROPOSED]]

**Say it like this:** "No database, so no queries. A result lookup is: validate the ID, check the folder has `result.json`, read the JSON. Slices memory-map arrays, and meshes are cached files. It's a key-value store where the key is a folder name."
