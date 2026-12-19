## Level 5: Advanced Engineering

These questions go past what is built into what you would do next and why. Keep two things clearly apart: what was done, and what is proposed. Everything new is marked [[PROPOSED]].

### Q109. Why bf16 autocast instead of fp16, and what precision risks remain?

**Answer:** bf16 has the same 8-bit exponent as fp32, so it has the same dynamic range. Gradients don't underflow, and no `GradScaler` is needed. fp16 has a 5-bit exponent and needs loss scaling. The cost of bf16 is precision: it has only 7 mantissa bits. That is why sensitive parts stay in fp32:
- the losses call `.float()` before the sigmoid and BCE;
- attention masks use −1e4 rather than extreme values, so they stay finite.

**Reasoning:** Explain the range-versus-precision trade-off and where the code protects against it.

**Concept:** A floating-point number = sign × mantissa × 2^exponent. More exponent bits give more range; more mantissa bits give more precision.

**Project example:** Training uses `torch.autocast("cuda", dtype=torch.bfloat16)`, and the RTX 4050 (Ada) supports bf16 natively. Peak training memory was about 1.1–1.2 GB in the benchmark.

**Likely follow-ups:**
- *Does bf16 change the results?* Evaluation thresholds float32 probabilities produced after a bf16 forward pass. Any effect would be far below the differences between models, but it wasn't measured separately.
- *What about older GPUs without bf16?* Fall back to fp16 with `GradScaler`. [[PROPOSED]]

**Say it like this:** "bf16 keeps fp32's exponent range, so I don't need loss scaling. It just loses precision. I keep the loss computations in float32 and use finite mask values in attention so nothing overflows or turns into NaN."

### Q110. How would you scale training to multiple GPUs?

**Answer:** [[PROPOSED]] Use `DistributedDataParallel`:
1. Run one process per GPU.
2. Give each rank a different share of the 6000 sampled indices per epoch, each from its own seeded generator.
3. Keep the per-GPU batch at 16. The effective batch grows, so scale the learning rate or drop gradient accumulation.
4. Use SyncBatchNorm for the U-Net. The Swin model uses LayerNorm and doesn't need it.
5. Only rank 0 runs validation and checkpointing.

The `ThreadedBatchLoader` works per process unchanged.

**Reasoning:** Name the parts that need changing: sampling, the batch-size/LR relationship, normalisation, and I/O.

**Concept:** *Data parallelism:* each GPU holds a full copy of the model and processes different data. Gradients are averaged with all-reduce.

**Project example:** Today a single GPU trains each model in 25–124 minutes. At this scale, multi-GPU would be for running seeds or sweeps in parallel, not for speeding up one run.

**Likely follow-ups:**
- *What is the bottleneck now?* Data loading and the GPU are roughly balanced: about 188 steps per epoch, with 8 reader threads.
- *Model parallelism?* Not needed. The model is under 10 M parameters.

**Say it like this:** "I'd use DDP with one process per GPU, shard the sampled slices by rank, adjust the learning rate for the bigger effective batch, and let only rank zero validate and save. Honestly, at this model size, the better use of extra GPUs is running several seeds at once."

### Q111. How would you move from 2.5D to a full 3D model?

**Answer:** [[PROPOSED]]
- Use patch-based training with 3D patches of 128³ voxels or smaller, and swap in 3D convolutions or 3D windowed attention.
- At inference, use sliding windows with overlap and Gaussian weighting.
- The data cache already stores full cropped volumes (Zk, 4, 192, 192), so the reader would load 3D sub-blocks instead of slice stacks.
- The memory budget is the main constraint on 6 GB: use a batch of 1–2 with gradient checkpointing.

**Reasoning:** Show you know what changes (patching and stitching) and what stays the same.

**Concept:** *Sliding-window inference* predicts overlapping patches and blends them, so predictions near patch edges get support from neighbouring patches.

**Project example:**
- Preprocessing, labels, metrics and the serving layer are already volume-level and would not change.
- The swappable parts are the model registry `build_model` and `predict_slices`.

**Likely follow-ups:**
- *Is 3D expected to be better?* Usually somewhat, especially for TC and ET boundaries along the slice direction. That would need to be measured.
- *Cost?* Several times more compute and memory per sample.

**Say it like this:** "I'd switch to 3D patches with 3D convolutions or windowed attention, then stitch predictions with overlapping Gaussian-weighted windows. Everything around the model already works on whole volumes, so the change is confined to the model and the slice predictor."

### Q112. How would you add uncertainty estimation?

**Answer:** [[PROPOSED]] Three options, from cheapest to most expensive:
1. **TTA variance:** run flipped versions of the input and use the per-voxel disagreement. `tta_flip` already exists.
2. **MC dropout / drop-path at test time:** sample several stochastic forward passes.
3. **A deep ensemble:** train several seeds and use their spread. This is the most reliable option.

Then report per-region uncertainty summaries, and flag cases whose uncertain volume is large for review.

**Reasoning:** Uncertainty is what makes a segmentation tool safe to put in front of a person.

**Concept:**
- *Epistemic uncertainty* comes from the model not knowing. Ensembles capture it.
- *Aleatoric uncertainty* is ambiguity in the data itself, such as blurry boundaries.

**Project example:** `predict_slices(..., tta_flip=True)` already averages two predictions. Returning their difference would be a small change.

**Likely follow-ups:**
- *Is the model calibrated?* Not measured. Dice-trained models are often overconfident. [[PROPOSED]] Measure expected calibration error per region.
- *How to show it in the UI?* As an extra overlay layer, like `pred` and `gt`.

**Say it like this:** "The cheapest step is to return the disagreement between the normal and flipped predictions, since flip-TTA already exists. The best is a small ensemble of seeds. Either way, I'd flag cases with a lot of uncertain tumour volume for human review."

### Q113. How would you detect domain shift from a new scanner or site?

**Answer:** [[PROPOSED]]
- **Input monitoring:** compare per-modality intensity statistics after normalisation, brain volume and slice count against the training distribution. `inventory` already has metadata on every training case.
- **Output monitoring:** track the distribution of predicted tumour volumes, the fraction of empty predictions, and the uncertainty.
- **Ground truth:** periodically label a sample of new cases and compute Dice.

Raise an alert when any of these drifts beyond a threshold.

**Reasoning:** Without labels you can still watch the inputs and outputs.

**Concept:** *Covariate shift:* the input distribution changes while the task stays the same. Typical causes are a new scanner, protocol or field strength.

**Project example:** MSD comes from several institutions, but the test split is drawn from the same pool, so it doesn't measure performance on an unseen site. That is stated as a limitation.

**Likely follow-ups:**
- *How to fix it once detected?* Fine-tune on labelled local data, or use harmonisation or domain-randomisation augmentation.
- *Does z-score normalisation solve it?* Partly. It removes scale and offset differences but not differences in contrast or noise.

**Say it like this:** "I'd log input statistics and output statistics for every case, such as tumour volume and the empty-prediction rate, and compare them to the training distribution. Then I'd label a small sample from the new site to measure Dice directly. The current test set is the same pool as training, so it can't tell us about a new scanner."

### Q114. How would you export the model for faster or more portable inference?

**Answer:** [[PROPOSED]]
1. Export with `torch.onnx.export` from a (1, 12, 192, 192) input, with a dynamic batch dimension.
2. Run it with ONNX Runtime, using the CUDA or TensorRT provider on GPU or the default CPU provider.
3. Optionally use fp16 or INT8 quantisation.
4. Validate it: compare the ONNX outputs to PyTorch outputs on test cases, with a tolerance on probabilities and Dice.

The shift mask and the `rel_index` gather are static per input size, so they export cleanly.

**Reasoning:** Never deploy an exported model without checking it matches the original.

**Concept:** *ONNX* is a framework-neutral graph format, so the model can run without PyTorch.

**Project example:** The current Docker image ships CPU PyTorch, and inference takes about 11 s per case. A smaller runtime would shrink the image and could reduce CPU latency.

**Likely follow-ups:**
- *Risks of INT8?* Accuracy loss at thin boundaries, especially for ET. Validate per region.
- *What about `torch.compile`?* A simpler first step that stays inside PyTorch.

**Say it like this:** "I'd export to ONNX with a dynamic batch, run it in ONNX Runtime, and gate the release on the exported model matching PyTorch's Dice on the test set. Quantisation would come only after that, checked per region, because ET is where small boundary errors hurt."

### Q115. Break down the inference latency. Where would you optimise first?

**Answer:** The measured totals are about 1.7 s on GPU and about 11 s on CPU in Docker, per case. Each request records separate timings: `preprocess_s` (loading and normalising), `inference_s` (the model) and `total_s`. On CPU the model forward pass dominates. On GPU, loading NIfTI files and writing outputs become a large share.

Where to optimise: on CPU, the model's runtime (Q114) or a GPU. On GPU, I/O: avoid recompressing, and write the NIfTI asynchronously. [[PROPOSED]]

**Reasoning:** Measure first; the code already separates the timings.

**Concept:** *Amdahl's law:* speeding up one part only helps in proportion to that part's share of the total time.

**Project example:**
- The `timing` dict from `Predictor.predict`.
- `total_s` from the service, shown in the UI.
- The benchmark measured about 430–445 slices per second of model throughput on the GPU.

**Likely follow-ups:**
- *Batch size?* 16 slices per forward pass. Larger batches help on GPU up to the memory limit.
- *Is TTA used?* Off by default. It would double the model time.

**Say it like this:** "The service records preprocessing, model and total time separately. On CPU the model dominates, so I'd optimise the runtime or add a GPU. On GPU it's about 1.7 seconds and I/O becomes a big share, so that's next."

### Q116. How would you make the backend horizontally scalable?

**Answer:** [[PROPOSED]]
1. Move results from the local `results/` folder to shared storage, such as an object store or a shared volume.
2. Put inference behind a job queue: the API returns a job ID, and GPU workers take jobs and write the results.
3. Make the API stateless so any replica can serve slices and meshes.
4. Add a small database for job metadata and status.
5. Have the frontend poll for status or use a websocket.

**Reasoning:** Today's design is single-node on purpose. Know exactly which assumptions break.

**Concept:** A *stateless service* keeps no per-user data in memory or on local disk, so any replica can handle any request.

**Project example:**
- Uvicorn runs 1 worker.
- `threading.Lock` serialises GPU use.
- `_prune` keeps 50 results on local disk.

All three are single-node assumptions.

**Likely follow-ups:**
- *Why not just add Uvicorn workers?* Each worker loads its own model copy, and the locks don't coordinate across processes, so the GPU would be oversubscribed.
- *How long are synchronous requests now?* Seconds, which is fine for one user and not for many.

**Say it like this:** "The current design is single-node on purpose: one process, a lock around the GPU, results on local disk. To scale, I'd move results to shared storage, put inference behind a queue with GPU workers, and make the API stateless with job status in a small database."

### Q117. What are the security risks of loading checkpoints with `weights_only=False`?

**Answer:** PyTorch checkpoints are pickles. With `weights_only=False`, loading a malicious file can execute arbitrary code. The risk here is limited because the model path is set by the operator in config, not uploaded by users, and is mounted read-only in Docker.

Hardening options [[PROPOSED]]:
- store weights as safetensors, with the config in separate JSON;
- or use `weights_only=True` with an allow-list of safe types;
- and verify a checksum of the model file at startup.

**Reasoning:** Admit the risk, explain why it is contained, and state the fix.

**Concept:** *Deserialisation attacks:* pickle can instantiate arbitrary objects and call functions while loading.

**Project example:**
- `load_checkpoint_model` uses `weights_only=False` because the checkpoint contains a config dict and the TSA text tokens.
- The model volume is mounted `:ro`.

**Likely follow-ups:**
- *Could a user upload a model?* No. No endpoint accepts models.
- *Supply chain risk?* Anyone who replaces the file on disk can run code. That is why a checksum helps.

**Say it like this:** "Torch checkpoints are pickles, so loading an untrusted one can run code. Here only the operator controls the file and it's mounted read-only, so the exposure is small. I'd still move to safetensors plus a checksum so it's safe by construction."

### Q118. What would a CI pipeline for this project contain?

**Answer:** [[PROPOSED]]
1. Lint and type-check (ruff, mypy).
2. Run the 48 unit and API tests on CPU. They use synthetic phantoms and tiny models, so no dataset or GPU is needed.
3. Build the frontend (`npm run build`, type-check).
4. Build the Docker image and run a smoke test: start it, hit `/health`, and run one prediction with a fixed sample.
5. Optionally run a regression job: evaluate the deployed checkpoint on a few fixed cases and fail if Dice drops by more than a tolerance.

**Reasoning:** The tests were designed to run without data, which makes CI cheap.

**Concept:** A *regression gate* blocks merges that silently worsen model quality.

**Project example:** The tests build phantoms such as a sphere tumour in a block brain. The API tests set `MODEL_PATH` to a tiny model and a 5 MB upload limit.

**Likely follow-ups:**
- *Is there CI now?* No. Tests are run locally with `pytest` (48 passing).
- *Why a quality gate?* A preprocessing change can pass unit tests but still shift accuracy.

**Say it like this:** "Lint, type-check, the 48 tests on CPU since they use synthetic phantoms, a frontend build, a Docker smoke test, and ideally a small Dice regression check on fixed cases so a preprocessing change can't quietly hurt accuracy. CI isn't set up yet; tests run locally."

### Q119. How reproducible are the results, and what would make them more so?

**Answer:** What exists now:
- the split is fixed with seed 42 and saved to `splits.json`;
- configs are saved with each checkpoint;
- every RNG is seeded and its state is restored on resume;
- per-epoch logs are kept (`train_log.jsonl`);
- per-patient results are stored as JSON.

What it lacks:
- cuDNN non-determinism is not disabled, so reruns differ slightly;
- there is one seed per experiment;
- environment versions are listed in `requirements.txt`, not a lockfile.

Improvements [[PROPOSED]]: three seeds per experiment, `torch.use_deterministic_algorithms` for debugging runs, and a lockfile plus a dataset hash.

**Reasoning:** Separate *repeatable* (same code and data give similar results) from *bit-exact*.

**Concept:** *Seed variance:* the same configuration with a different seed gives a different score. Differences smaller than that spread aren't meaningful.

**Project example:** The E3 vs E1 mean difference (+0.009) has a CI that crosses zero. Seed variance could be of a similar size, so I don't claim E3 beats E1 overall.

**Likely follow-ups:**
- *Is the split reproducible?* Yes, deterministic from seed 42 and saved.
- *Is the data versioned?* MSD is a fixed public release. The derived cache can be rebuilt with `prepare_data.py`.

**Say it like this:** "The split, configs, seeds, RNG states and per-patient results are all saved, so the pipeline can be rerun. It isn't bit-exact because of GPU non-determinism, and each experiment was trained once. Multiple seeds is the main thing I'd add before trusting small differences."

### Q120. Would post-processing help, and how would you test it?

**Answer:** [[PROPOSED]] Common options:
- remove small connected components outside the largest tumour;
- if the predicted ET volume is below a threshold, relabel it as necrosis, which reduces false-positive ET on cases with no ET;
- fill holes.

Tune the thresholds on the **validation** set only, then apply them once to the test set. Use the paired bootstrap to check whether the change helps.

**Reasoning:** It is easy to overfit post-processing to test data, so name the protocol.

**Concept:** *Connected components* are groups of touching voxels with the same label (6- or 26-connectivity).

**Project example:** Three test patients have no ET. A single ET false positive there costs a full 1.0 of Dice, and an ET-volume threshold targets exactly that. None of this has been done.

**Likely follow-ups:**
- *Risk?* Deleting real small lesions, such as multifocal tumours.
- *Where in the code?* After `regions_to_brats` in the predictor, controlled by a config flag.

**Say it like this:** "Removing small components and suppressing tiny ET predictions usually helps ET Dice, mainly on patients without ET. I'd tune the thresholds on validation only and confirm with the paired bootstrap on test. I haven't done it, so it's not in the numbers."

### Q121. How would you build an ensemble, and is it worth it here?

**Answer:** [[PROPOSED]] Average the sigmoid probabilities of several models, for example E3 and E5, or E3 trained with three seeds, then threshold. The pieces exist already: `predict_slices` returns probabilities, so averaging two predictor outputs is simple.

Is it worth it? E3 is better on TC and E5 on ET, and their means tie, so they make different errors. That is the condition under which ensembles help. The cost is 2× the inference time and memory.

**Reasoning:** Use the result pattern to justify the proposal.

**Concept:** *Ensembling* reduces variance. It helps most when the members' errors are not correlated.

**Project example:** E5 ET 0.773 vs E3 0.750; E3 TC 0.813 vs E5 0.798. Test mean Dice 0.822 vs 0.823.

**Likely follow-ups:**
- *How to validate?* On the validation set first, then once on test with the paired bootstrap.
- *Deployment impact?* About 3.4 s on GPU instead of about 1.7 s. Acceptable for offline use.

**Say it like this:** "E3 and E5 tie on average but win on different regions, which is exactly when an ensemble helps. I'd average their probabilities, check on validation, then confirm on test. It doubles inference time, which is fine here."

### Q122. How would you integrate with a hospital system that uses DICOM?

**Answer:** [[PROPOSED]]
1. Accept DICOM series by receiving them from PACS (C-STORE) or through DICOMweb STOW-RS.
2. Convert them to NIfTI with a tool like dcm2niix.
3. Identify the four sequences using SeriesDescription and the acquisition parameters, with a manual mapping as fallback.
4. Co-register them to one grid and skull-strip, since MSD inputs are already co-registered and skull-stripped.
5. Run inference.
6. Return the result as DICOM-SEG or as an RT Struct.

**Reasoning:** The model expects preprocessed inputs; real hospital data arrives raw.

**Concept:** *DICOM-SEG* is the standard DICOM object for segmentation masks, so PACS viewers can display it.

**Project example:**
- `validate_volumes` already rejects mismatched shapes.
- `resample_if_needed` already handles spacing.

What is missing is registration and skull stripping. Without them, real scans would not resemble the training data.

**Likely follow-ups:**
- *Hardest part?* Reliably identifying the sequences, and preprocessing that matches the training data.
- *Privacy?* De-identify data, or run inside the hospital network. Avoid sending PHI out.

**Say it like this:** "The model expects four co-registered, skull-stripped volumes, which is what MSD provides. Hospital data is raw DICOM. So I'd add conversion, sequence identification, registration and skull stripping in front, and return DICOM-SEG so it shows up in PACS."

### Q123. What monitoring and observability would you add in production?

**Answer:** [[PROPOSED]]
- **Metrics:** request rate, latency percentiles per stage (`preprocess_s`, `inference_s`, `total_s`), error rate by status code, GPU memory and utilisation, queue depth, and disk usage of `results/`.
- **Model metrics:** the distribution of predicted volumes, the empty-prediction rate, and uncertainty.
- **Logs:** structured JSON with the prediction ID, without patient data.
- **Alerts:** for 5xx spikes, latency above a target, and drift.

**Reasoning:** Ops metrics tell you whether the system is up. Model metrics tell you whether it is still right.

**Concept:** The *four golden signals*: latency, traffic, errors and saturation.

**Project example:**
- `/health` reports `model_loaded` and `cuda_available`; `/model/info` reports the device.
- The timings already exist per request.
- Docker has a HEALTHCHECK.

**Likely follow-ups:**
- *What would you log per prediction?* ID, timings, volumes, model version. No images.
- *Tooling?* Prometheus metrics endpoint plus Grafana, or a cloud equivalent.

**Say it like this:** "Standard service metrics like latency, errors, traffic and GPU saturation, plus model-level signals like predicted volume distribution and empty-prediction rate that warn of drift. Logs would be keyed by prediction ID and contain no patient data. The building blocks, a health endpoint and per-stage timings, already exist."

### Q124. How would you version and roll out a new model safely?

**Answer:** [[PROPOSED]]
1. Name each artifact with its experiment, epoch and a hash. Store the config and evaluation report next to it.
2. Report `model_version` in `/model/info` (which already shows the checkpoint name) and in every `result.json`.
3. Roll out in stages:
   - shadow mode: the new model runs alongside the old and its outputs are compared but not shown;
   - a canary percentage of traffic;
   - full rollout.
4. Keep the previous model ready for instant rollback: it is just a different `MODEL_PATH`.

**Reasoning:** A model is a deployable artifact like code, and it needs the same release discipline.

**Concept:**
- *Shadow deployment:* run the new version on real traffic without affecting users.
- *Canary:* send a small share of traffic to the new version first.

**Project example:**
- The deployed model is chosen by the `MODEL_PATH` environment variable and mounted read-only.
- `best.pt` includes its config, epoch and metric.

So the switch is configuration only.

**Likely follow-ups:**
- *What counts as a regression?* Test Dice below the current model's CI, or a higher empty-prediction rate in shadow.
- *Database migration?* None needed; results are files.

**Say it like this:** "Every model gets a version tag that shows up in health and in each result. I'd run a new one in shadow on real cases, compare, canary it, then switch. Since the model path is just configuration, rollback is a restart."

### Q125. How would you reduce the Docker image size and startup time?

**Answer:** [[PROPOSED]]
- Use a multi-stage build so build tools don't end up in the final image.
- Keep the CPU-only torch wheel, which is already used, or replace PyTorch with ONNX Runtime.
- Remove unused dependencies.
- Load the model once at startup (already done) and warm it up with a dummy batch.

Startup today is model loading plus imports. HEALTHCHECK reports the container healthy once the server answers and the model has loaded.

**Reasoning:** Image size affects deploy speed and attack surface.

**Concept:** *Multi-stage builds* compile in one stage and copy only the artifacts into a slim runtime stage.

**Project example:**
- Base image `python:3.12-slim`, CPU torch, non-root `appuser`, HEALTHCHECK.
- The 26.8 MB model is mounted rather than baked in.

**Likely follow-ups:**
- *Why mount the model?* To swap models without rebuilding, and to keep the image generic.
- *GPU image?* It needs a CUDA base and the NVIDIA container runtime, which makes it larger.

**Say it like this:** "It already uses a slim Python base, CPU-only torch and a mounted model. Next I'd use a multi-stage build and possibly replace PyTorch with ONNX Runtime, which would cut the image a lot. Then I'd warm up the model at startup so the first request isn't slow."

### Q126. How would you add authentication and multi-user isolation?

**Answer:** [[PROPOSED]]
1. Put an identity provider in front, using OIDC through hospital SSO, and validate JWTs in a FastAPI dependency.
2. Store an owner ID with each result in a small database.
3. Check ownership on every read: result, slices, meshes, report.
4. Add per-user rate limits and audit logs of who viewed which prediction.

**Reasoning:** Today the unguessable UUID is the only "access control", and that is not authentication.

**Concept:**
- *Authentication* proves who you are.
- *Authorisation* decides what you may access.
- *Audit logging* records access, which medical settings require.

**Project example:**
- `valid_id` plus `uuid4().hex`: a capability-URL model.
- Default CORS origins: 5173 and 8080.
- The docs state there is no auth.

**Likely follow-ups:**
- *Is the UUID guessable?* 122 random bits, so it is practically unguessable. But links can leak.
- *Where in the code?* A dependency on each router, plus an owner field written in `service.run`.

**Say it like this:** "Right now anyone with a result link can view it. That's acceptable for a demo but not real access control. I'd add SSO through OIDC, store an owner with each result, check ownership on every endpoint and keep an audit log."

### Q127. How would you handle very large or unusual inputs safely?

**Answer:** These checks exist:
- a 200 MB upload limit;
- validation of the NIfTI header;
- `validate_volumes`: shape, size, finiteness and constancy checks;
- a brain mask of at least 1000 voxels;
- resampling only if the spacing is far from 1 mm.

[[PROPOSED]] Additions:
- cap the header dimensions before loading, for example at most 512 per side, to prevent decompression bombs;
- cap the number of slices;
- add a timeout per inference;
- reject anisotropic spacings that would explode in size when resampled.

**Reasoning:** Validate early and cheaply, before allocating memory.

**Concept:** A *decompression bomb* is a small compressed file that expands to a huge size.

**Project example:**
- `_save_upload` checks the header size field but not the declared dimensions.
- nibabel would allocate the full array.

**Likely follow-ups:**
- *What error codes?* Bad input → 422 or 400; too big → 413.
- *What does 4D input do?* `validate_volumes` requires 3D, so it gets a 422.

**Say it like this:** "Uploads are size-capped, the header is checked and the volumes are validated for shape, finiteness and a real brain. The gap is that the declared dimensions aren't checked before nibabel allocates, so I'd cap them to block decompression bombs and add an inference timeout."

### Q128. What is the memory profile of one inference request?

**Answer:** Roughly:
- inputs: 4 × 240 × 240 × 155 float32 ≈ 143 MB, plus the cropped float32 image;
- probabilities on the original grid: 3 × 8.9 M float32 ≈ 107 MB;
- boolean regions ≈ 27 MB;
- uint8 view volume ≈ 36 MB;
- model weights: 26.8 MB;
- GPU activations for a batch of 16 slices: small for this model.

The peak is a few hundred MB per request.

**Reasoning:** Estimate from shapes and dtypes. Being able to do this quickly is a skill interviewers test.

**Concept:** *Memory estimation:* elements × bytes per element. float32 = 4, uint8 and bool = 1.

**Project example:** The service converts to uint8 for display and writes `pred.npy` as uint8, so stored results are compact.

**Likely follow-ups:**
- *How to reduce it?* Keep the probabilities in float16, or skip the full-grid probabilities and uncrop only the thresholded masks. [[PROPOSED]]
- *Concurrent requests?* They multiply the CPU memory. The lock only serialises the model call.

**Say it like this:** "About 143 MB of float32 input, 107 MB of probabilities on the full grid, then smaller uint8 and boolean arrays, so a few hundred megabytes at peak per request. The easiest saving is to uncrop thresholded masks instead of full probabilities."

### Q129. How would you speed up data preparation for a 10× larger dataset?

**Answer:** [[PROPOSED]]
- Run `prepare_data.py` per case in parallel with a process pool. Cases are independent.
- Write the outputs to fast local SSD.
- Skip cases that are already processed, using an inventory checkpoint.
- Store float16, as now.
- Consider sharded formats such as zarr for cloud storage.

Training would read the same way: seek-reads per slice stack scale with the number of files, not their total size.

**Reasoning:** The pipeline is embarrassingly parallel per patient.

**Concept:** An *embarrassingly parallel* task splits into independent pieces with no communication between them.

**Project example:**
- The cache is float16 `.npy`, one file per patient.
- `inventory.json` records the shapes and errors.
- 484 cases were processed with zero crop loss.

**Likely follow-ups:**
- *Disk usage?* Float16 halves it compared with float32. Brain cropping removes background.
- *Sampling at scale?* The `resample` logic samples slice indices, so it scales linearly with the number of slices.

**Say it like this:** "Each patient is independent, so I'd parallelise preprocessing across processes and make it resumable by skipping finished cases. The training reader already does random seek-reads per patient file, so it scales fine; at cloud scale I'd consider zarr."

### Q130. How would you evaluate fairness or subgroup performance?

**Answer:** [[PROPOSED]] Stratify the per-patient metrics by:
- tumour size (small vs large WT volume);
- ET present vs absent;
- institution and scanner, if that metadata were available;
- patient demographics, if available.

Report the Dice and HD95 per subgroup with bootstrap CIs.

**Reasoning:** An average can hide a group the model consistently fails.

**Concept:** *Subgroup analysis* checks whether performance is consistent across populations.

**Project example:**
- MSD gives no demographic or site labels per case.
- Tumour volume and ET presence can be derived from per-patient results.

**Likely follow-ups:**
- *A known weak subgroup?* Small or absent ET. ET has the lowest Dice and the most variance.
- *Why care?* Clinical tools must not fail silently for a group.

**Say it like this:** "MSD has no site or demographic labels, so I can't do a true fairness analysis. What I can do is stratify by tumour size and ET presence from per-patient results, where small ET is the known weak spot. With site metadata, I'd report Dice per site with confidence intervals."

### Q131. How would you train with fewer labels, or use unlabelled scans?

**Answer:** [[PROPOSED]]
- **Self-supervised pretraining:** for example, masked image modelling on unlabelled MRI, then fine-tune the Swin encoder.
- **Semi-supervised learning:** pseudo-labels from a teacher, kept only where confidence is high; or mean-teacher consistency.
- **Active learning:** have experts label the cases with the highest model uncertainty first.

**Reasoning:** Labels are the costly resource in medical imaging.

**Concept:** *Pretraining* learns generic features from unlabelled data so that less labelled data is needed later.

**Project example:**
- The Swin encoder is trained from scratch.
- Its 5.13 M parameters would be the part to pretrain.

**Likely follow-ups:**
- *Would ImageNet pretraining help?* Domain mismatch, and 12-channel input, make it awkward. MRI self-supervision fits better.
- *How to measure the gain?* Learning curves: Dice vs. number of labelled patients.

**Say it like this:** "I'd pretrain the encoder on unlabelled MRI with masked image modelling, then fine-tune. Beyond that, pseudo-labelling or active learning, where experts label the cases the model is least sure about. I'd show the gain as Dice against the number of labelled patients."

### Q132. How would you make the frontend handle slow networks and large results?

**Answer:** Already in place:
- slices load as small PNGs on demand;
- they are cached by the browser (`Cache-Control: max-age=3600`);
- Plotly is lazy-loaded;
- meshes are face-capped at 60,000 per region;
- labels are coloured client-side.

[[PROPOSED]] Prefetch neighbouring slices, compress the mesh JSON (gzip at nginx, or a binary format), and show progress for long uploads.

**Reasoning:** Fetch only what the user looks at.

**Concept:** *Lazy loading* and *HTTP caching* reduce the bytes transferred before the page becomes interactive.

**Project example:**
- `slice_png` sets the cache headers.
- `colorize()` runs in `SliceViewer.tsx`.
- `prediction_id` lives in the URL hash, so a reload restores the view.

**Likely follow-ups:**
- *Why not send the whole volume?* Tens of MB vs a few KB per slice.
- *Why colour in the browser?* Toggling overlays and changing opacity then needs no extra requests.

**Say it like this:** "The viewer fetches one small PNG per slice on demand, caches them for an hour and colours the labels in the browser, and the 3D library only loads when you open that tab. Next I'd prefetch neighbouring slices and compress the meshes."

### Q133. How would you test the model beyond unit tests?

**Answer:**
- **Behavioural tests:**
  - flip invariance (predictions on flipped inputs should flip);
  - intensity robustness (small scale changes shouldn't change Dice much);
  - empty brain → empty prediction;
  - a phantom sphere → a roughly spherical prediction. [[PROPOSED]]
- **Regression set:** fixed cases with expected Dice ranges.
- **Text sensitivity** (done): zero, shuffled and random tokens.

**Reasoning:** Unit tests check the plumbing; behavioural tests check the model's behaviour.

**Concept:** *Metamorphic testing:* when you know how the output should change for a given change to the input, you can test without labels.

**Project example:**
- The 48 tests cover preprocessing, labels, losses, metrics, models and the API.
- `evaluate.py` runs the text sensitivity check.

**Likely follow-ups:**
- *Why test flip invariance?* Training used flips, so a violation suggests a bug in the pipeline.
- *Tolerance?* Statistical, for example Dice ≥ 0.95 between flipped and unflipped predictions.

**Say it like this:** "Beyond unit tests, I'd add behavioural checks: flipped input should give flipped output, small intensity changes should barely move Dice, an empty brain should give nothing. I already ran one such test, the text-ablation check, and it's what showed the text model ignores the text."

### Q134. What would you need before calling this "clinical grade"?

**Answer:** [[PROPOSED]] A long list:
- external, multi-site validation on unseen hospitals;
- prospective evaluation;
- calibration and uncertainty;
- failure-mode analysis;
- a preprocessing pipeline for raw DICOM;
- authentication, auditing and data protection;
- a quality management system with documented requirements, risk analysis and traceability;
- regulatory clearance as software as a medical device (for example FDA 510(k) or CE marking under MDR).

**Reasoning:** Show you know the gap between a research tool and a medical device.

**Concept:** *SaMD (software as a medical device):* software intended for medical purposes is regulated by risk class.

**Project example:** The README and the report both say "research and education only; not for clinical use". The report's side statement explicitly avoids anatomical claims.

**Likely follow-ups:**
- *What is the most important missing piece?* External validation; everything else depends on it.
- *Could it be used as a second reader?* Only after validation and approval.

**Say it like this:** "It's a research tool and labelled as such. Clinical grade would need external multi-site validation, calibrated uncertainty, a real DICOM pipeline, security and audit, a quality management system and regulatory clearance. External validation comes first because everything else rests on it."

### Q135. If you had one more month, what would you do, in priority order?

**Answer:** [[PROPOSED]]
1. Three seeds for E1/E3/E5, to separate real effects from seed noise.
2. A 3D or patch-based baseline, plus nnU-Net as a reference point.
3. Validation-tuned post-processing and an E3+E5 ensemble.
4. Uncertainty from TTA and the ensemble.
5. Evaluation on an external dataset (for example BraTS from a different year or site).
6. CI with a Dice regression gate.
7. Engineering items: safetensors, upload dimension caps, and a fix for the `predict_sample` 500.

**Reasoning:** Order by how much each item strengthens your claims, not by novelty.

**Concept:** *Prioritisation by risk reduction:* first fix what could invalidate your conclusions.

**Project example:**
- The non-significant E3−E1 difference makes seeds the top priority.
- The known `predict_sample` gap is a quick fix.

**Likely follow-ups:**
- *Why not a bigger model first?* Without seeds I couldn't tell whether it was really better.
- *Why nnU-Net?* It's the standard strong baseline; comparing against it is expected.

**Say it like this:** "First, more seeds, because my closest comparisons are within noise. Then a proper 3D and nnU-Net baseline, then post-processing and an E3-plus-E5 ensemble with uncertainty, and an external test set. Small engineering fixes I already know about would go in along the way."
