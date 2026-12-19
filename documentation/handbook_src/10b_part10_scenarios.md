## 10.10 Failure scenarios, answered from the implementation

Each scenario follows the same structure:

- **What happens** — traced through the real code.
- **Protection today** — what already exists `[[IMPLEMENTED]]`.
- **Should be added** — what a production version needs `[[PROPOSED]]`.

![Figure: technical request flow through proxy, API, service, predictor and disk](ARCHITECTURE_DIAGRAMS/d04_technical_workflow.mmd)

This sequence diagram is the map for every scenario below. A request travels from the browser through a proxy (Vite in development, nginx in Docker) to FastAPI. FastAPI validates and saves the upload, then hands the slow work to a thread pool. `InferenceService` runs the `Predictor` inside a lock. The results are written as files into a folder named by the prediction id, and later requests (report, slices, mesh) read those files. A failure can happen at any arrow; the scenarios below say which arrow and what the code does about it.

### 10.10.1 "What happens if the database becomes unavailable?"

**There is no database in this project.** Nothing is stored in PostgreSQL, MySQL, MongoDB, SQLite or any other database. Results are stored as **plain files on disk**, one folder per prediction (`results/<prediction_id>/`). So the honest answer to this question is "there is no database to fail" — but the interviewer's real question is "what happens when your *storage* fails?". The storage equivalents are:

**(a) The results folder is full or not writable.**

- What happens: `service.run` calls `d.mkdir(...)`, `np.save(...)` and `nib.save(...)`. If the disk is full or permissions are wrong, these raise `OSError`. In `/predict`, the broad `except Exception` turns this into **400 "Could not read NIfTI input: OSError ..."**. In `/predict/sample/{name}` it becomes a **500**. A half-written result folder can remain, but it is never served, because `result_dir()` only accepts a folder that contains `result.json`, and `result.json` is written last.
- Protection today: the temporary upload folder is always deleted (`finally`); old results are pruned to `MAX_RESULTS` (default 50), which bounds disk use; partially written results are invisible to clients.
- Should be added: map `OSError` to 507 or 503 with an honest message; check free disk space in `/health`; write results to a temporary folder and rename it atomically when complete; clean up incomplete folders.

**(b) The model file is missing or corrupt.** This is the closest thing to "the database is down", because without the weights nothing works.

- What happens: at startup, `lifespan` calls `service.load()`. Any exception is caught and stored in `load_error`; the API still starts. `/health` returns `"status": "degraded"`, `"model_loaded": false` and the error text. `/model/info` returns 503. Prediction endpoints call `service.run`, which raises `RuntimeError("Model not loaded: ...")`, mapped to **503 Service Unavailable**. The frontend shows an amber dot with the message and disables the Run and Upload buttons.
- Protection today: the API stays up and explains itself, instead of crash-looping. The Docker image also has a `HEALTHCHECK` that calls `/health`.
- Should be added: a readiness check that fails when `model_loaded` is false (so an orchestrator does not send traffic to a broken instance); verifying the file's sha256 (already recorded in `model_card.json`) at load time.

### 10.10.2 "What happens if an API request fails?"

- What happens: if the server is unreachable, `fetch` throws and `req()` reports "Cannot reach the backend at /api. Is the FastAPI server running?". If the server returns an error status, `req()` reads FastAPI's `detail` field and throws it as the error message. `UploadPanel.run()` catches it, stops the spinner (`finally { setBusy(false) }`) and shows the message in a red card. For slice images, `SliceViewer` shows the error text under the canvas.
- Protection today: clear messages; the UI never hangs in a "busy" state after an error; the user can simply retry.
- Should be added: automatic retry with back-off for idempotent GETs (slices, report); a request timeout on the client (a very slow CPU prediction currently just waits); and an asynchronous job API (submit -> job id -> poll) so long predictions do not depend on one open HTTP connection. In Docker, nginx already allows 600 s (`proxy_read_timeout 600s`).

### 10.10.3 "What happens if the user provides invalid input?"

Different kinds of invalid input are stopped at different layers (see the table in 10.6):

| Invalid input | Where it is stopped | Status |
|---|---|---|
| Only three modalities | `predict()` before any file is saved | 422 |
| A PNG or DICOM file | `_save_upload` extension check | 400 |
| A text file renamed to `.nii.gz` | gzip magic or NIfTI header check | 400 |
| A 2 GB file | Streaming size check stops after 200 MB | 413 |
| Four valid NIfTI files from different patients or grids | affine/shape check in `load_separate_modalities` | 422 |
| A volume full of NaN | `validate_volumes` | 422 |
| An empty (all-zero) modality | "constant volume" check | 422 |
| A tiny image (e.g. 32x32x8) | "Volume too small" | 422 |
| A non-brain image with almost nothing non-zero | "Brain mask has <1000 voxels" | 422 |
| A label file with values 0,1,2,3 sent as "BraTS" | `validate_brats_labels` | 422 |
| A label of a different size | "Ground-truth label shape does not match" | 422 |
| `label_convention=abc` | FastAPI `Literal` type | 422 |

- Protection today: every case above is rejected with a specific message; tests 42-46 cover the most important ones.
- Should be added: validating *before* saving the remaining files when one is already invalid (today each file is checked as it is saved); detecting the wrong label convention automatically (values {0,1,2,3} almost certainly mean MSD); rejecting non-skull-stripped input (see next scenario).

### 10.10.4 "What happens if the AI model returns an incorrect result?"

This is the most important scenario for an ML system, so be very clear: **the system cannot tell by itself that a prediction is wrong.**

- What happens: the model always returns *some* segmentation. If it misses a small tumour, or paints healthy tissue, the API returns that result with status 200, exactly like a correct one. Example from the real test set: BRATS_380 is a small tumour that the deployed model largely misses (WT Dice 0.33).
- Why errors happen in this project:
  - **Distribution shift**: the model was trained only on MSD/BraTS 2016-17 data (co-registered, skull-stripped, 1 mm). A scan from another scanner or protocol may look different enough to confuse it.
  - **Unsupported preprocessing**: if the scan is *not* skull-stripped, the brain mask (all non-zero voxels) includes the skull and the whole head, the z-score statistics change, and the crop is centred on the head. Validation passes, but predictions become unreliable.
  - **2.5D limits**: the model only sees one neighbour slice on each side, so it can produce fragments that a 3D model would join or remove.
- Protection today `[[IMPLEMENTED]]`:
  - A disclaimer in every report and in the UI: research prototype, not a diagnosis.
  - If the user provides ground truth, Dice/IoU/HD95 are computed and shown, so errors are visible.
  - The report shows `mean_probability_inside`, and its `confidence_note` explicitly says the probabilities are **not calibrated**, so they show relative certainty only.
  - Region nesting is enforced, so at least the output is anatomically consistent (ET ⊆ TC ⊆ WT).
  - The report gives the number of connected components; many small components can hint at a noisy prediction.
- Should be added `[[PROPOSED]]`:
  - **Input quality checks**: detect missing skull-stripping (for example, the fraction of non-zero voxels or the brain-mask shape), unusual intensity histograms, or wrong orientation.
  - **Out-of-distribution (OOD) detection**: flag inputs whose features differ strongly from the training data.
  - **Calibration** (for example temperature scaling on the validation set) so probabilities mean something, and an "uncertain" flag when many voxels are near 0.5.
  - **Test-time augmentation and ensembles**: disagreement between flipped predictions or between models is a useful uncertainty signal (`predict_slices` already has an unused `tta_flip` option).
  - **Human review**: in any clinical setting, a radiologist must check and correct the masks; the tool should support editing, not replace judgement.

> **Interview tip:** Never say "the model is accurate, so this rarely matters". Say: "The system cannot detect its own errors. I reduced the risk with validation, a fixed threshold chosen in advance, honest uncertainty wording and ground-truth metrics, and I would add QC, calibration and human review before any real use."

### 10.10.5 "What happens if the model fails during a request?"

- GPU **out of memory**: PyTorch raises `torch.cuda.OutOfMemoryError`, which is a subclass of `RuntimeError`, so `/predict` returns **503** with the CUDA message. The lock is released (it is used in a `with` block), the temporary folder is deleted, and the next request can succeed. Inference uses batches of 16 slices of 192x192 with bf16, which needs far less than 1 GB, so this mainly happens when another program fills the GPU.
- Any other exception inside the model: in `/predict` it falls into `except Exception` -> 400 (misleading, see 10.7); in `/predict/sample` -> 500.
- Should be added: fall back to CPU on GPU OOM; distinguish client errors (4xx) from server errors (5xx) precisely; alerting.

### 10.10.6 "What happens if two requests arrive simultaneously?"

To answer this you need three ideas:

- **async**: `predict` is an `async def` function. While it waits for the upload to arrive (`await upload.read(...)`), the server's single event loop can serve other requests, such as slice PNGs for another user.
- **thread pool**: the slow, CPU/GPU-heavy work (loading NIfTI, running the model) is sent to a thread pool with `run_in_threadpool`, so it does not freeze the event loop.
- **lock**: `InferenceService` has `self._lock = threading.Lock()`, and `predictor.predict` runs inside `with self._lock:`. Only one prediction uses the model at a time.

So when two predictions arrive together:

1. Both uploads are received concurrently, each into its own temporary folder (`tempfile.mkdtemp`), so files never collide.
2. Both are loaded and validated concurrently in threads.
3. The first to reach the lock runs the model; the second **waits** until the first finishes. With the GPU this is about 2 s; on CPU about 11 s.
4. After the lock, metrics, report and file writing for both can overlap. Each writes to its own folder named by a fresh `uuid4().hex`, so results never overwrite each other.

Why the lock exists `[[INFERRED]]`: two simultaneous forward passes on one small GPU would compete for memory and could run out of memory; serialising them gives predictable latency and memory use.

Known limits:

- The service runs as **one process** (`uvicorn ... --workers 1` in the Dockerfile). Requests queue behind the lock, so throughput is roughly one prediction at a time. Ten users submitting together means the last waits ten predictions.
- `_prune()` runs after each prediction and deletes the oldest folders beyond `MAX_RESULTS`. Two predictions pruning at the same moment use `rmtree(..., ignore_errors=True)`, so they do not crash; but a user still viewing an old result can find it deleted (404).
- Two simultaneous first requests for the same mesh both compute the marching cubes and both write `mesh_pred.json`. This wastes work but gives the same content.
- Should be added: a job queue with workers (for example a task queue in front of GPU workers), per-user rate limits, and horizontal scaling with shared storage (object storage instead of local folders).

### 10.10.7 "What happens if the same operation executes twice?"

- What happens: uploading the same scan twice creates **two different prediction ids** and two folders, and runs the model twice. There is no deduplication. `GET` requests (report, slice, mesh, download) are naturally **idempotent** — calling them twice returns the same data and changes nothing (the mesh is cached after the first call).
- Protection today: none needed for correctness — results are deterministic for the same input in inference mode (`model.eval()`, no dropout), so both runs give the same masks. Pruning bounds the disk impact.
- Should be added: hash the uploaded files (for example sha256 of all inputs plus the model's sha256) and return the existing result if it was already computed. This is called **idempotent submission** or **content-addressed caching**.

### 10.10.8 "What happens with a very large upload?"

- `_save_upload` reads the upload in 1 MB chunks and counts the bytes. When the total passes `MAX_UPLOAD_MB` (200 MB by default), it raises **413 Payload Too Large** and stops reading; the partial file is deleted with the temporary folder.
- In Docker, nginx also limits the request body to 400 MB (`client_max_body_size 400m` — four files of up to 200 MB each would exceed it only in extreme cases).
- A normal BraTS modality is about 2-10 MB compressed, so 200 MB per file is generous.
- Should be added: a total-request limit in the app as well; rejecting the request early using the `Content-Length` header.

### 10.10.9 "What happens if the server restarts?"

- Results are files on disk, so they **survive restarts**. In Docker they live in the named volume `results`, which also survives container re-creation (`docker compose down` keeps named volumes unless you pass `-v`).
- The model is loaded again at startup by `lifespan` (a few seconds).
- A prediction that was running at the moment of the restart is lost; the client gets a network error and must retry.
- The browser can reopen a previous result after a refresh because the app stores the prediction id in the URL hash (see 10.10.11).

### 10.10.10 "What happens if inference is slow (CPU only)?"

- The Docker backend image is CPU-only. Whole-volume inference took about 11 s there; the 2.5D model processes all brain slices (about 140) in batches of 16.
- The HTTP request simply stays open until the result is ready. The frontend shows a spinner with "uploading & running inference...". nginx allows up to 600 s.
- Because of the lock, other users wait during this time.
- Should be added: GPU image (documented in the README: CUDA base image, cu128 wheel, `DEVICE=cuda`, `gpus: all`), an async job API with progress, model optimisations (ONNX/TensorRT export, larger batch, channels-last), and multiple workers.

### 10.10.11 "What happens if the user refreshes the browser?"

- After every prediction, `App.tsx` sets `window.location.hash = result.prediction_id`. On page load, if the hash is 32 hex characters, the app calls `GET /results/{id}` and restores the result, then fetches the report.
- So a refresh, or sharing the URL with someone who can reach the same server, shows the same result. It is not secret: anyone with the id and network access can view it (no authentication — see below).

### 10.10.12 "What happens if a pruned or unknown result is requested?"

- `result_dir()` returns `None` if the id is not 32 hex characters or the folder (with `result.json`) does not exist. Every endpoint turns `None` into **404 "Prediction not found"** (or "Not found"). Test 47 covers this.
- The frontend shows the error; the hash restore silently ignores it.

### 10.10.13 "What happens with a corrupted NIfTI file?"

- If the gzip stream is corrupted at the start, `gzip.open(...).read(4)` raises `OSError` -> 400 "corrupt gzip stream".
- If the header is fine but the data is truncated, nibabel raises an error while loading in `load_separate_modalities` -> it is not a `ValidationError`, so it falls into `except Exception` -> **400 "Could not read NIfTI input: ..."**. This is the intended use of that broad clause.

### 10.10.14 "What happens if the user selects the wrong label convention?"

- MSD labels are 0/1/2/3; BraTS labels are 0/1/2/4.
- If MSD labels are sent as "BraTS", value 3 fails `validate_brats_labels` -> 422.
- If BraTS labels are sent as "MSD", value 4 fails `msd_to_brats` ("Unexpected MSD labels") -> 422.
- A label file that only contains 0/1/2 (no enhancing tumour) is valid in both conventions, but means different things: 1 and 2 swap between edema and core. That case **cannot be detected** and would produce wrong ground-truth metrics. Protection: the UI shows both conventions with their meanings in the dropdown. Should be added: show a warning when only 0/1/2 are present.

### 10.10.15 "What about security failures?"

- **No authentication or authorisation exists.** Anyone who can reach the server can upload scans and read any result whose id they know. Ids are random 128-bit values, which makes guessing impractical, but this is not access control.
- CORS is restricted to configured origins (`CORS_ORIGINS`), which limits which *websites* can call the API from a browser, not who can call it.
- Uploads cannot write outside the temporary folder and ids cannot escape the results folder (tests 47 and the server-chosen file names).
- The backend container runs as a non-root user; the model is mounted read-only.
- Should be added for any real deployment: authentication (for example OAuth2/OIDC), per-user result ownership, HTTPS, rate limiting, audit logging, and data-protection measures for medical images (de-identification, retention limits).

## 10.11 Summary table: protections that exist vs should be added

| Area | Exists today | Should be added |
|---|---|---|
| Unit + integration tests | 48 tests, all passing | CI on every push; E2E Playwright test |
| Input validation | 12 layers (extension to brain mask) | Auto-detect label convention; skull-stripping check |
| Error mapping | Specific 4xx codes, 503 for model not loaded | Precise 5xx for storage errors |
| Model errors | Disclaimer, GT metrics, uncalibrated-probability note, nesting | QC, OOD detection, calibration, TTA, human review |
| Concurrency | async uploads, thread pool, GPU lock, unique uuid folders | Job queue, multiple workers, rate limits |
| Storage | Files on disk, pruning, invisible partial results | Atomic folder rename, disk checks, object storage |
| Observability | Access logs, `/health`, timing, training JSONL | Structured logs, request ids, metrics, alerting |
| Security | Safe file names, strict ids, CORS, non-root container | Authentication, HTTPS, rate limiting, audit trail |
