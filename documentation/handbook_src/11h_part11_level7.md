## Level 7: Scenario-Based Questions

Each scenario describes a situation in production or during development. Answer in this order:

1. what you check first (the evidence);
2. the likely causes, given how *this* system is built;
3. the immediate mitigation;
4. the permanent fix.

### Q163. Inference latency suddenly jumps from ~2 s to ~15 s. What do you do?

**Answer:**
1. Check `/health` (`cuda_available`) and `/model/info` (`device`). If the device reads "cpu", CUDA wasn't available at startup and the model fell back to CPU, which takes about 11 s. That alone explains the jump.
2. Otherwise compare `preprocess_s` with `inference_s` in recent results. If preprocessing grew, look for inputs that needed resampling (non-1 mm spacing) or very large inputs.
3. Check whether requests are queued behind the lock (concurrent users).
4. Check GPU contention from other processes, or thermal throttling.

**Reasoning:** The per-stage timings narrow the cause to a single stage.

**Concept:** *Differential diagnosis with telemetry:* compare where the time goes now against the baseline.

**Project example:**
- `timing` in every `result.json`.
- `/health` reports `cuda_available`; `/model/info` reports `device`.
- `resample_if_needed` only runs when the spacing deviates by more than 0.05 mm.

**Likely follow-ups:**
- *Mitigation?* Restart with the GPU correctly exposed, or reduce concurrent load.
- *Prevention?* Alert on the device reading "cpu", and on p95 latency. [[PROPOSED]]

**Say it like this:** "First, the health and model-info endpoints: if the model is on CPU, that's the whole story, since CPU is about 11 seconds. If not, the saved timings tell me whether it's preprocessing, for example inputs that need resampling, or the model itself, or requests queuing behind the GPU lock."

### Q164. Training crashes with CUDA out-of-memory. What do you do?

**Answer:**
1. Check what changed: batch size, crop size, model width, or another process using the GPU (`nvidia-smi`).
2. Mitigate by halving `batch_size` and doubling `grad_accum`. That keeps the effective batch at 32.
3. Check that bf16 autocast is on.
4. Resume from `last.pt`. The atomic save means it's intact.

If memory grows over time, look for tensors kept in Python lists (for example losses without `.item()`).

**Reasoning:** Separate a static OOM (configuration too big) from a leak (memory growing).

**Concept:** *Gradient accumulation* trades steps for memory while keeping the same effective batch.

**Project example:**
- Config: `batch_size: 16`, `grad_accum: 2`.
- `peak_gpu_mem_gb` is logged per epoch (about 1.2 GB).
- `-o` command-line overrides change settings without editing files.

**Likely follow-ups:**
- *Does halving the batch change results?* Slightly. The accumulated gradient is equivalent, but the batch statistics differ (the U-Net uses BatchNorm).
- *Leak signs?* `peak_gpu_mem_gb` rising every epoch.

**Say it like this:** "Check `nvidia-smi` for other processes and what config changed. The quick fix is halving the batch and doubling accumulation, which keeps the effective batch the same, then resuming from the last checkpoint. If peak memory climbs epoch after epoch, it's a leak, usually a tensor kept alive in a list."

### Q165. A hospital wants to use your tool on their patients next week. What do you say?

**Answer:** Not for clinical decisions. It's unvalidated outside MSD, not a regulated device, and expects preprocessed inputs. What I can offer:
- a research evaluation on de-identified retrospective cases, inside their network, with their clinicians labelling a sample;
- a comparison of Dice against their expert;
- a clear agreement that the outputs are not used in patient care.

**Reasoning:** Patient safety and regulation come before enthusiasm.

**Concept:** *Retrospective validation* tests on past cases without affecting care. It's the first step before any prospective use.

**Project example:**
- "Research and education only" in the README and every report.
- The report's laterality caveat.
- The DICOM gap described in Q122.

**Likely follow-ups:**
- *What data would you need?* De-identified scans with all four sequences, plus expert segmentations for a subset.
- *Where should it run?* On-premises, so no patient data leaves the hospital.

**Say it like this:** "Not for patient care. It's not validated on their scanners or regulated. I'd propose a retrospective research study inside their network on de-identified cases, compare it with their radiologists' segmentations, and only then talk about anything more."

### Q166. On a new scanner, Dice drops from 0.82 to 0.65. Why, and what do you do?

**Answer:** Likely causes:
- domain shift: different contrast, noise, resolution or field strength;
- preprocessing mismatch: not skull-stripped, not co-registered, different orientation;
- a sequence mix-up, such as T1 and T1ce swapped.

What to check, in order:
1. View inputs and overlays side by side.
2. Compare the normalised intensity histograms with the training data.
3. Check the spacing and orientation.
4. Confirm the sequence mapping.

Fixes: correct the preprocessing; fine-tune on a few labelled local cases; add intensity and contrast augmentation. [[PROPOSED]]

**Reasoning:** Rule out data-pipeline errors before blaming the model.

**Concept:** *Domain adaptation:* adjust a model to a new data distribution, often with a small amount of labelled target data.

**Project example:**
- `gpu_augment` only covers mild intensity changes (scale 0.9–1.1, shift ±0.1).
- MSD is preprocessed, so the model has never seen skull or misregistration.

**Likely follow-ups:**
- *How many cases to fine-tune?* Start with 10–20 labelled cases and use a learning curve to decide.
- *How to avoid forgetting?* Mix MSD data into fine-tuning batches, and re-check on the MSD test set.

**Say it like this:** "First I'd make sure it's really the scanner and not my pipeline: look at the inputs, check skull stripping, registration, orientation and that the sequences aren't swapped. If the inputs are right, it's domain shift, and I'd fine-tune on a small labelled local set while re-checking the original test set so it doesn't forget."

### Q167. The server's disk is full. What happened, and how do you fix it?

**Answer:** Each result folder holds view volumes, `pred.npy`, `gt.npy`, a NIfTI, JSON files and meshes: tens of MB. `_prune` keeps 50 results by modification time, so the expected footprint is bounded. Look for:
- pruning failing, for example a permission error or files locked on Windows;
- leftover temporary upload directories, if the process was killed before `finally` ran;
- logs or Docker images growing.

Mitigation: delete the oldest result folders, then restart. Fix: alert on disk usage, set a size-based limit as well as a count limit, and clean temp directories at startup. [[PROPOSED]]

**Reasoning:** Find what is actually using the space (`du`) before deleting anything.

**Concept:** *Bounded retention policies* by count, by size and by age.

**Project example:** `MAX_RESULTS = 50` and `_prune` sorted by `st_mtime`; `shutil.rmtree(tmp)` in `finally`.

**Likely follow-ups:**
- *Would users lose results?* Pruned results return 404; the frontend shows "not found".
- *Better design?* Object storage with lifecycle rules. [[PROPOSED]]

**Say it like this:** "Results are capped at 50 by pruning, so I'd first check with `du` whether pruning is failing, or whether it's orphaned temp uploads, logs or Docker layers. Clear the oldest data, then add a size-based cap, a disk alert and startup cleanup of temp folders."

### Q168. A user wants to upload DICOM files. What happens now, and what would you build?

**Answer:** Today it's rejected. `_save_upload` only accepts `.nii` or `.nii.gz` with a valid NIfTI header, so the user gets a clear 400. To support DICOM, build the pipeline from Q122:
1. accept a zip or folder per series;
2. convert it (dcm2niix);
3. identify the sequences;
4. register them and skull-strip;
5. continue with the existing pipeline.

Respond quickly with a job ID, because conversion and registration take time. [[PROPOSED]]

**Reasoning:** First describe the current behaviour exactly, then the design.

**Concept:** *DICOM* stores one file per slice with rich metadata. *NIfTI* is one file per volume with an affine.

**Project example:** The extension check and the header-size check at 348/540 are why DICOM is rejected cleanly instead of crashing.

**Likely follow-ups:**
- *Privacy?* DICOM headers contain PHI. De-identify on upload or never store the headers.
- *Validation?* Check all four sequences are present and the geometry is consistent after registration.

**Say it like this:** "Right now it's rejected cleanly with a 400, because only NIfTI is accepted and its header is checked. To support DICOM, I'd add conversion, sequence detection, registration and skull stripping in front, run it as a background job, and strip the identifiers in the DICOM headers."

### Q169. Someone uploads a malicious file. What protects the server?

**Answer:**
1. The extension check.
2. The server-chosen filename inside a fresh temp directory, so there's no path traversal.
3. A 200 MB streaming cap.
4. The gzip magic check and header-size check before nibabel parses anything.
5. `validate_volumes` checks shape, finiteness and constancy.
6. Errors map to 4xx codes, and the temp dir is always deleted.
7. The container runs as non-root.

Remaining risks: decompression bombs (declared dimensions are not capped) and parser bugs in nibabel or zlib. [[PROPOSED]] Cap the header dimensions and set memory limits on the container.

**Reasoning:** Layered defences, and honesty about the gaps.

**Concept:** *Attack surface:* every parser that touches untrusted input is a possible entry point.

**Project example:**
- `test_non_nifti_content_rejected`, `test_upload_limit`.
- The Docker `appuser`.
- The model is mounted read-only.

**Likely follow-ups:**
- *Can they overwrite the model?* No: read-only mount, non-root user, no write path to it.
- *Can they read other users' results?* Only with the 32-hex UUID.

**Say it like this:** "Several layers: extension, server-chosen names, a size cap, magic-byte and header checks before parsing, volume validation, a non-root container and a read-only model. The gap is a decompression bomb, since I don't yet cap the declared dimensions, so that's the fix I'd add."

### Q170. 100 users hit "predict" at once. What happens?

**Answer:**
- FastAPI accepts the uploads; each streams into its own temp dir.
- `run_in_threadpool` dispatches inference into the thread pool, which has a default size limit.
- Inside, the lock lets one inference run at a time, at about 1.7 s each on GPU, so the last user waits roughly 100 × 1.7 s ≈ 3 minutes, plus pre- and post-processing.
- Memory grows with every request waiting with its volume loaded.
- nginx's 600 s timeout probably holds, but the browser experience is bad, and disk churn from 100 results exceeds the 50-result pruning limit.

**Reasoning:** Trace the request path and do the arithmetic.

**Concept:** *Queueing:* when arrival rate exceeds service rate, waiting time grows without bound.

**Project example:** `threading.Lock`, `run_in_threadpool`, `MAX_RESULTS = 50`, `proxy_read_timeout 600s`.

**Likely follow-ups:**
- *Quick mitigation?* Rate-limit at nginx, and return 503 when the queue is too long.
- *Real fix?* Job queue, workers, shared storage (Q116).

**Say it like this:** "They all upload, then queue on the GPU lock at about 1.7 seconds each, so the last user waits around three minutes, memory climbs with all the waiting volumes, and pruning starts deleting results that are only seconds old. Short term, I'd rate-limit; properly, it needs a job queue and workers."

### Q171. You need to roll out E5 to replace E3. Walk me through it.

**Answer:**
1. Confirm the evidence: the test mean ties (0.823 vs 0.822); ET is better and TC is worse. So the reason to switch has to be ET specifically, and that should be confirmed on validation.
2. Test the E5 checkpoint loads in the service. `load_checkpoint_model` restores its learned tokens.
3. Run both on a fixed set of cases and compare.
4. Change `MODEL_PATH`, restart, and check `/health` and `/model/info` (checkpoint name).
5. Keep E3's file for a one-step rollback.

Add a `model_version` field to results so outputs can be traced to a model. [[PROPOSED]]

**Reasoning:** Decide on evidence, deploy reversibly.

**Concept:** *Reversible deployments:* the previous version stays one config change away.

**Project example:**
- The model path is an environment variable, mounted `:ro`.
- E5 has 9.013 M parameters vs E3's 7.013 M, slightly slower.

**Likely follow-ups:**
- *Would you switch?* Not on these numbers; they tie overall. An ensemble might be better.
- *Do existing results change?* No. Saved results stay as they are.

**Say it like this:** "First question: should we? They tie overall, with E5 better on ET and worse on TC. If ET is the priority, I'd check the model loads in the service, compare both on fixed cases, switch the model path and keep E3 ready for rollback. I'd also start stamping each result with the model version."

### Q172. A dataset arrives using BraTS labels {0,1,2,4} instead of MSD {0,1,2,3}. What breaks?

**Answer:** `prepare_data.py` uses `msd_to_brats`, which expects MSD labels. Given BraTS labels it would remap them wrongly: 1→2, 2→1, and leave 4 unmapped. The resulting regions would be wrong. The per-case assertions would likely fail, but only if they compare against the wrong convention.

Fix:
- detect the convention from the set of unique labels (3 present means MSD; 4 present means BraTS);
- or make the convention an explicit flag;
- convert accordingly, and keep the region-count assertions.

The inference service already accepts a `label_convention` parameter for ground-truth uploads.

**Reasoning:** Label conventions are a classic silent failure mode.

**Concept:** *Schema validation:* check that the values match the expected vocabulary before converting.

**Project example:** `msd_to_brats` {0:0, 1:2, 2:1, 3:4}. The service's label conversion and validation in `run` handle the convention for uploaded labels.

**Likely follow-ups:**
- *How would you notice in training?* Possibly not at all; the loss looks normal. Hence the assertions.
- *Which check is most robust?* Assert the label values are a subset of the expected set.

**Say it like this:** "My prep script assumes MSD numbering, so BraTS labels would get swapped. Edema and necrosis would trade places and label 4 would fall through. I'd validate the unique label values first and pick the conversion explicitly. The serving side already takes the convention as a parameter."

### Q173. Users report that results "disappear" after a while. Why?

**Answer:** That's `_prune`: only the 50 most recent results are kept, by modification time. Once 50 newer predictions exist, older IDs return 404. Shared links and bookmarked `#prediction_id` URLs break. Other possible causes: running the container without the Compose `results` volume, so a restart wipes results, or a manual cleanup.

**Reasoning:** Know your own retention policy.

**Concept:** *Retention vs expectations:* users treat links as permanent unless told otherwise.

**Project example:** `MAX_RESULTS = 50`. The frontend restores from the URL hash, then shows "not found" on 404.

**Likely follow-ups:**
- *Fix?* Make the limit configurable, show expiry in the UI, offer a NIfTI and report download (already available), and use persistent storage. [[PROPOSED]]
- *Is the volume persistent in Compose?* Yes: Compose mounts a named `results` volume at `/data/results`, so restarts keep results; only pruning removes them.

**Say it like this:** "That's by design: the server keeps only the 50 newest results, so older links start returning 404. I'd make the limit configurable, tell users results expire and point them to the NIfTI and report downloads."

### Q174. The GPU isn't available inside the Docker container. Why, and does it matter?

**Answer:** The Docker image installs **CPU-only** torch, and Compose doesn't request GPUs. So the container always runs on CPU (about 11 s per case). That's intentional for portability.

For GPU you would need:
- a CUDA-enabled torch build;
- the NVIDIA Container Toolkit on the host;
- a `gpus` request in Compose;
- and to verify that `/health` shows `cuda_available: true` and `/model/info` shows `device: cuda`. [[PROPOSED]]

**Reasoning:** Know the difference between a misconfiguration and a deliberate design.

**Concept:** *Container GPU access:* containers see GPUs only through the NVIDIA runtime and an explicit device request.

**Project example:**
- `python:3.12-slim` + CPU torch.
- The Predictor picks `cuda` if available, otherwise `cpu`.
- `cuda_available` in `/health` and `device` in `/model/info`.

**Likely follow-ups:**
- *Would bf16 still be used?* Only on CUDA. On CPU autocast is skipped.
- *Image size impact?* CUDA wheels add GBs.

**Say it like this:** "It's on purpose. The image ships CPU-only PyTorch so it runs anywhere, at about 11 seconds a case. For GPU I'd use a CUDA build, install the NVIDIA toolkit on the host, request the GPU in Compose and confirm the health endpoint reports CUDA."

### Q175. A teammate's change drops validation Dice by 3 points. How do you find the cause?

**Answer:**
1. Diff the saved configs. `best.pt` stores the config.
2. Diff the code changes.
3. Run the unit tests. Preprocessing and label tests catch common bugs.
4. Rerun evaluation of the *old* checkpoint with the new code. If its score drops too, the bug is in preprocessing or evaluation, not training.
5. Bisect the commits if needed.

**Reasoning:** Isolate train-time and eval-time effects by holding the checkpoint fixed.

**Concept:** *Bisection:* binary search over changes to find the one that introduced the regression.

**Project example:** The config is saved in the checkpoint; `evaluate.py` can evaluate any checkpoint; there are 48 tests.

**Likely follow-ups:**
- *Common culprits?* Channel order in `context_stack`, normalisation, label mapping, threshold.
- *How to prevent it?* A Dice regression gate in CI (Q118).

**Say it like this:** "I'd re-evaluate the old checkpoint with the new code. If it also drops, the bug is in preprocessing or evaluation, not training. Then diff configs and code, run the tests, and bisect if needed. A small Dice regression check in CI would have caught it."

### Q176. The prediction for one patient has a tumour blob in the wrong hemisphere. What do you investigate?

**Answer:**
1. Compare it with the ground truth, if available.
2. Check whether the blob is a false positive in a bright region. Vessels or artefacts on T1ce can mimic ET.
3. Check that the input modalities are in the right order, since a swapped modality gives bizarre outputs.
4. Check for an orientation flip. The display rotation (`rot90`) is for display only, but if the uploaded affine is unusual, the report's side statement uses axis codes.

Fix: post-processing for small components, if validated (Q120); flag the case for review.

**Reasoning:** Separate model errors, input errors and display errors.

**Concept:** *Failure-mode analysis:* categorise errors so each category gets the right fix.

**Project example:**
- The viewer can overlay `pred` and `gt` on each modality.
- The 3D view shows the region meshes.
- The report computes the side from the WT centroid only.

**Likely follow-ups:**
- *Does the report's side statement still hold?* It uses the WT centroid, so a large false blob could shift it.
- *What would you log?* The case ID and the error type, for the error-analysis set.

**Say it like this:** "I'd overlay it on each modality to see if it's a bright artefact the model mistook for enhancement, then check the modality order and orientation of the upload. If it's a genuine model false positive, I'd add the case to an error set and consider validated small-component removal."

### Q177. Training was killed at epoch 18 of 40. What do you do?

**Answer:** Rerun the same command. `_maybe_resume` loads `last.pt` and restores:
- the model, optimiser and scheduler;
- epoch 19 as the start;
- the best metric, patience counter and history;
- all RNG states.

Training continues as if uninterrupted, apart from GPU non-determinism. Then find the cause of the kill (memory, power, a reboot) and fix it.

**Reasoning:** This was designed for, and it happened in practice.

**Concept:** *Checkpoint/restart fault tolerance.*

**Project example:** E5 was resumed from 5 completed epochs after a crash. The atomic `.tmp` → `replace` means `last.pt` was never corrupt.

**Likely follow-ups:**
- *What if `last.pt` is corrupt?* It shouldn't be, thanks to the atomic save; `best.pt` is a fallback for the weights.
- *Is the log duplicated?* History is restored from the checkpoint, so the in-memory history is consistent.

**Say it like this:** "Run the same command again. It resumes from the last checkpoint with optimiser, schedule, early-stopping state and all random generators restored, so it's as if nothing happened. That actually happened with E5. Then I'd find out why it was killed."

### Q178. A reviewer says your E3 vs E1 claim is overstated. How do you respond?

**Answer:** Agree and correct it. The defensible claim is:
- E3 and E1 are statistically indistinguishable in mean Dice (+0.009, CI [−0.002, +0.019]);
- E3 has a lower WT HD95 (5.0 vs 8.9 mm);
- E3 was chosen on validation.

Change the wording everywhere it appears, and add seeds to settle it.

**Reasoning:** Fix the claim, not the reviewer.

**Concept:** *Claim calibration:* the strength of a claim should match the strength of the evidence.

**Project example:** `paired_bootstrap_test.md` already shows the CI; the README states that E3 vs E1 is not significant.

**Likely follow-ups:**
- *Would you remove the Swin?* No. It's still the validation winner and better on HD95. Just describe it accurately.
- *How many seeds?* At least three per model.

**Say it like this:** "They're right if anything implies E3 clearly beats the U-Net. The interval crosses zero. I'd reword it to 'statistically tied on Dice, better boundary distance, chosen on validation', and run more seeds to settle it."

### Q179. The 3D mesh view is slow or crashes the browser on some cases. Why?

**Answer:** Large tumours produce many faces. `region_mesh` increases the marching-cubes step until faces ≤ 60,000, but only up to step 6. A very large or irregular region at step 6 can still exceed the budget. The JSON is also uncompressed text, and three regions × two sources multiply the data. Low-end GPUs struggle with WebGL as well.

Fixes [[PROPOSED]]: quadric decimation to a strict face budget, binary or gzip transfer, and loading one region at a time.

**Reasoning:** Know where your budget can be exceeded.

**Concept:** *Mesh decimation* reduces the triangle count while preserving shape.

**Project example:** The step loop runs 2→6 with a 60,000-face target; `n_faces` is returned per region; Plotly Mesh3d is lazy-loaded.

**Likely follow-ups:**
- *Why not smaller meshes always?* Fine detail matters for small ET regions.
- *Is the mesh cached?* Yes, `mesh_{source}.json`, so only the first view pays the compute cost.

**Say it like this:** "The marching-cubes step increases until the mesh is under 60,000 faces, but it stops at step 6, so a big irregular tumour can still produce a heavy mesh, and it's sent as plain JSON. I'd add proper decimation to a hard budget and compress the transfer."

### Q180. A user asks: "Is this tumour on the left side?" The report says "towards 'L'". Is that safe to tell them?

**Answer:** No. The report explicitly says it's an image-geometry statement, not anatomy. MSD headers don't reliably encode patient orientation, so "L" means "towards increasing index along the axis labelled L by the affine", which may not be the patient's left. Anatomical laterality needs verified orientation from the original DICOM and a clinician's confirmation.

**Reasoning:** Laterality errors are a classic and serious medical error.

**Concept:** *Radiological vs neurological convention:* image left can be the patient's right, depending on display convention. That is why orientation must be explicit.

**Project example:** `side_of_midline` uses `nib.aff2axcodes`. The report includes the caveat text.

**Likely follow-ups:**
- *How could it be made safe?* Trusted affines from validated DICOM conversion, plus a test on known-orientation phantoms. [[PROPOSED]]
- *Why include it at all?* As a geometric descriptor for research, clearly labelled.

**Say it like this:** "No. The report deliberately says it's an image-geometry statement. These headers don't reliably encode patient orientation, so 'L' may not be the patient's left. Laterality needs verified orientation and a clinician."

### Q181. Your sample endpoint returns 500 for one sample. What's wrong?

**Answer:** This is the known gap. `predict_sample` doesn't catch `ValidationError`, unlike `/predict`, which maps it to 422. If a sample folder has invalid data (a mismatched label shape, a corrupt file), the exception reaches FastAPI as a 500.

Fix: wrap the call with the same exception mapping as `/predict` (ValidationError/ValueError → 422, RuntimeError → 503), add a test, and validate sample folders at startup. [[PROPOSED]]

**Reasoning:** Know your own open bugs and their exact fix.

**Concept:** *Consistent error mapping:* every endpoint should translate domain errors into the same HTTP codes.

**Project example:** In `main.py`, `predict` has the exception mapping and `predict_sample` doesn't.

**Likely follow-ups:**
- *Why wasn't it caught?* The tests only use valid samples.
- *Is it exploitable?* Not really; the sample names come from a whitelist. It's a robustness bug.

**Say it like this:** "That's a known gap: the sample endpoint doesn't catch validation errors the way the upload endpoint does, so bad sample data surfaces as a 500. The fix is the same exception mapping, plus a test with a broken sample."

### Q182. Management wants 99.9% uptime. What changes?

**Answer:** One container on one host can't guarantee that. [[PROPOSED]]
- At least two replicas behind a load balancer, with health checks.
- Shared result storage, so any replica can serve any result.
- A job queue, so in-flight work survives a restart.
- Rolling deploys.
- Monitoring and alerting with on-call.
- Backups of results, if they must persist.
- Define the SLO precisely: does "up" mean `/health` responds, or that predictions succeed within N seconds?

**Reasoning:** Uptime is a property of the whole system and its operations, not of the code.

**Concept:** 99.9% availability allows about 43 minutes of downtime per month.

**Project example:** Today: one Uvicorn worker, the Docker HEALTHCHECK (detection only, not failover), local disk results.

**Likely follow-ups:**
- *Biggest single point of failure?* The single host with local disk.
- *Cost?* At least double the compute, plus managed storage.

**Say it like this:** "With one container and local disk, you can't promise three nines; any restart or deploy is downtime. I'd run at least two replicas behind a load balancer, move results to shared storage, put work on a queue, deploy rolling and add alerting. First, I'd agree what counts as 'up'."

### Q183. You discover two patients in train and test might be the same person. What do you do?

**Answer:**
1. Verify it: compare image similarity and metadata.
2. If confirmed, it's leakage. Remove one copy from test, or move both into the same split.
3. Re-evaluate all models on the corrected test set and re-run the bootstrap.
4. Report the correction openly.

One leaked case out of 72 is likely to change the numbers only slightly, but the correction has to be made and reported anyway.

**Reasoning:** Data integrity comes before scores.

**Concept:** *Patient-level leakage:* the same patient across splits inflates test performance.

**Project example:**
- The split is by MSD case ID (seed 42, `splits.json`).
- Duplicate detection across IDs was not performed. [[PROPOSED]] Check image hashes and near-duplicates.

**Likely follow-ups:**
- *How to detect near-duplicates?* Correlation of downsampled volumes, or embedding similarity.
- *Do you need to retrain?* Only if the duplicate was in training and you move it. Re-evaluating is cheap.

**Say it like this:** "Verify it first. If it's real, that's leakage, so I'd fix the split, re-run evaluation and statistics on all models, and report the correction openly. I split by case ID and never ran a duplicate check, so I'd add one."

### Q184. An interviewer gives you a CT scan instead of MRI. What does your system do?

**Answer:** It needs four MRI sequences. A single CT volume fails the input requirements: four modalities are required, so the API returns 422 for missing modalities. If someone uploaded the CT four times as fake modalities, validation would pass (same shape, finite, non-constant). The model would then produce meaningless output, because CT intensities after z-scoring don't resemble MRI. Nothing currently detects that.

[[PROPOSED]] Add an out-of-distribution check on the input statistics, and an explicit modality check (for example, all four inputs identical → reject).

**Reasoning:** Explain what is enforced and what is not.

**Concept:** *Out-of-distribution input:* data unlike anything the model was trained on. Models usually fail silently on it.

**Project example:**
- `predict` requires all four modality files (422 otherwise).
- `validate_volumes` checks shape and validity, not semantics.

**Likely follow-ups:**
- *Cheapest OOD check?* Reject identical modalities; compare intensity histograms with training statistics.
- *Could it be retrained for CT?* A different task and data; the pipeline would carry over, the model wouldn't.

**Say it like this:** "With one CT file, the API rejects it because it needs four modalities. If someone copied the CT into all four slots, it would pass validation and give confident nonsense, because nothing checks that the inputs actually look like MRI. That's why I'd add an out-of-distribution check."
