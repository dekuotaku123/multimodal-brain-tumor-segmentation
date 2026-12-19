## 5.6 How the components communicate

There are exactly three kinds of communication in the serving system.

### 1. Browser ↔ backend: HTTP through the proxy

All frontend-to-backend communication is HTTP, made by the browser's `fetch` function inside `api.ts`. The `req()` helper:
- prefixes every path with `API_BASE` (default `/api`);
- turns a network failure into the message "Cannot reach the backend at /api. Is the FastAPI server running?";
- turns a non-2xx status into an `Error` whose message is FastAPI's `detail` text;
- parses the JSON body on success.

Images are the one exception: `SliceViewer.tsx` and the modality preview build image URLs with `api.sliceUrl(...)` and fetch them as PNG.

The complete set of messages is small:

| Request | Purpose | Answer |
|---|---|---|
| `GET /health` | Is the service up, is the model loaded, is CUDA available? | JSON |
| `GET /model/info` | Experiment name, parameters, input format, disclaimer | JSON |
| `GET /samples` | Names of bundled demo cases | JSON |
| `POST /predict` | Upload files and segment | JSON result |
| `POST /predict/sample/{name}` | Segment a bundled case | JSON result |
| `GET /results/{id}` | Stored result | JSON |
| `GET /results/{id}/report` | Report (`?format=md` for Markdown) | JSON / text |
| `GET /results/{id}/slice/{layer}/{axis}/{index}.png` | One 2D slice | PNG |
| `GET /results/{id}/mesh?source=pred` | 3D surfaces | JSON |
| `GET /results/{id}/download/prediction_seg.nii.gz` | Segmentation file | gzip file |

### 2. FastAPI ↔ service ↔ ML package: Python function calls

Inside the backend process there is no network at all. `main.py` calls methods on the single `service` object, which calls functions in `src/`. Data moves as NumPy arrays and Python dictionaries in memory. This is the fastest possible "communication": no copying to text, no sockets.

### 3. Service ↔ storage: file reads and writes

The service writes NumPy `.npy` files, JSON files and a NIfTI file. Later requests read them back. For slices it uses `np.load(..., mmap_mode="r")`, which maps the file into memory and reads only the bytes actually needed for one slice.

![Figure: component interaction after a prediction](ARCHITECTURE_DIAGRAMS/d07_component_interaction.mmd)

This sequence diagram shows the conversation over time, from top to bottom:
- On page load, `App.tsx` asks for health, model info and samples.
- The user starts a prediction; the API returns a `PredictionResult` JSON. The app writes the id into the URL hash.
- The app then asks for the report, which the service reads from `report.json`.
- The slice viewer asks for two PNGs per panel: the modality image (for example FLAIR axial 77) and the label image (`pred`). The service loads the volume with memory mapping, cuts out the slice, rotates it for display and encodes a PNG. The viewer then turns label values into colours itself.
- When the 3D tab is opened, `Mesh3D` asks for the mesh. The service either returns the cached `mesh_pred.json` or runs marching cubes once and caches the result.

> **Key idea:** The expensive work (inference) happens **once** per prediction. Everything after that is a cheap read of a saved file. That is why scrolling through slices is fast even on a CPU-only server.

## 5.7 How information travels through the system

![Figure: simple data flow](ARCHITECTURE_DIAGRAMS/d03_simple_dataflow.mmd)

This is the simplest view of the data, ignoring who does what. Read the arrow labels: they say what *shape* the data has at each step.
- NIfTI files travel over HTTP to the backend.
- The backend turns them into four arrays of 240 x 240 x 155.
- Preprocessing turns these into a stack of slices shaped (slices, 4, 192, 192).
- The model outputs three probability maps (WT, TC, ET).
- Post-processing (un-crop, threshold, hierarchy) produces one label map with values 0, 1, 2, 4.
- That map and its derived files are stored in `results/<id>/` and served to the viewer as PNG slices, mesh JSON, report JSON and a NIfTI download.

![Figure: detailed technical workflow of one upload](ARCHITECTURE_DIAGRAMS/d04_technical_workflow.mmd)

This is the same journey with every component named, in the exact order the code executes it. The numbered steps are:
1. The browser posts the multipart form to `/api/predict`.
2. The proxy forwards it to FastAPI as `/predict`.
3. `_save_upload` streams each file to a temporary folder in 1 MiB chunks, stopping with 413 if the size limit is exceeded, and checks the gzip and NIfTI headers.
4. The NIfTI files are loaded in a worker thread (`run_in_threadpool(load_separate_modalities)`), which also checks that every modality has the same shape and affine.
5. `service.run` runs in a worker thread too.
6. If a label was uploaded, it is converted to the BraTS convention, validated and turned into regions.
7. The prediction runs inside the lock.
8. `preprocess_case` validates, maybe resamples, builds the brain mask, z-scores and crops.
9. The loop sends batches of 16 slices (each 12 x 192 x 192) through the network under bf16 autocast when a GPU is used.
10. Logits come back for each slice.
11. Sigmoid, un-crop, threshold 0.5 and hierarchy enforcement produce nested masks.
12. The predictor returns probabilities, regions, label map, metadata and timing.
13. The service computes metrics (if a label exists) and the report.
14. Files are written into the result folder.
15. `_prune()` deletes the oldest folders beyond `MAX_RESULTS` (default 50).
16. The result dictionary goes back to `main.py`.
17. The browser receives `200` with JSON.
18. Then come the follow-up GETs (report, slices, mesh), which read files only. The mesh is computed on first request and cached.

### Shapes and sizes at each step (for one BraTS-sized case)

| Step | Data | Shape / type |
|---|---|---|
| Upload | 4 NIfTI files | a few MB each, compressed |
| After loading | `vols` dict | 4 x float32 (240, 240, 155) ≈ 34 MB each |
| After preprocessing | `img` | float32 (Zk, 4, 192, 192), Zk = slices that contain brain |
| Model input per batch | `x` | (16, 12, 192, 192) float32 |
| Model output per batch | logits | (16, 3, 192, 192) |
| After un-crop | `probs` | float32 (3, 240, 240, 155) |
| Final | `labelmap` | uint8 (240, 240, 155), values 0/1/2/4 |
| Stored for viewing | `view.npy` | uint8 (4, 240, 240, 155) |

## 5.8 Where data is stored

### What is stored

![Figure: the result store — a file layout, not a database](ARCHITECTURE_DIAGRAMS/d08_storage.mmd)

This diagram uses the notation normally used for database tables, but here each "table" is a **folder** and each "column" is a **file**. Read it as:
- `RESULTS_DIR` contains zero or more prediction folders (at most `MAX_RESULTS`, default 50).
- Each prediction folder is named by its `prediction_id`, a 32-character hexadecimal string from `uuid.uuid4().hex`.
- Inside are:
  - `result.json` — the summary returned by `POST /predict`;
  - `report.json` — the measured-findings report;
  - `view.npy` — four display-ready modality volumes as 8-bit integers;
  - `pred.npy` — the predicted label map;
  - `gt.npy` — the ground-truth label map, only if a label was uploaded;
  - `prediction_seg.nii.gz` — the downloadable segmentation, saved with the input's affine so it lines up with the original scan in any medical viewer;
  - `mesh_pred.json` / `mesh_gt.json` — added later, the first time the 3D view is opened.
- `SAMPLES_DIR` separately contains optional demo cases, each with a 4D `image.nii.gz` and a `label.nii.gz`.

Other stored data:
- **Model weights**: `artifacts/checkpoints/deploy/model.pt` (in Docker: mounted at `/models/model.pt`, read-only).
- **Training cache** (offline only, not in Git): `data_cache/`.
- **Experiment outputs** (in Git): `artifacts/results/`, `artifacts/figures/`, `artifacts/checkpoints/*/train_log.jsonl`.
- **Uploads**: only temporarily, in a `tempfile.mkdtemp(prefix="bts_")` folder that is deleted in the `finally` block of `/predict`, whatever happens.
- **Frontend state**: only in the browser tab's memory and the URL hash.

### Why files and not a database

[[IMPLEMENTED]] The project stores results as files. Reasons, all visible in the code:
- **The data is arrays, not rows.** A label map is 240 x 240 x 155 = 8,928,000 bytes. Databases are built for many small records you search by field. NumPy files are the natural format for arrays and can be memory-mapped, so reading one slice reads only that slice.
- **The only query is "get by id".** There is no searching, joining or filtering. A folder named after the id is a perfect key-value store.
- **Nothing is updated after creation** (except the add-once mesh cache). There is no risk of two users editing the same record, which is the main job of database transactions.
- **Zero extra infrastructure.** No database server to install, configure, secure or back up. The Docker setup needs only a named volume (`results`).

### Trade-offs of files on disk

| Aspect | Files on disk (this project) | A database / object store |
|---|---|---|
| Setup | Nothing to install | Needs a server or cloud service |
| Large arrays | Natural (`.npy`, memory-mapped) | Usually stored as blobs or in object storage anyway |
| Search ("all predictions with WT > 50 mL") | Not possible without scanning every folder | Easy with an index |
| Multiple backend machines | Do not share a local disk | Shared by design |
| Users and permissions | None | Can be added |
| Cleanup | `_prune()` by modification time | Retention policies, TTL |

[[PROPOSED]] If the system had many users and machines, you would keep the arrays in **object storage** (for example S3) and put the small metadata (id, owner, time, volumes, status) in a **database** such as PostgreSQL.

## 5.9 How errors are handled

Errors are caught in **layers**, from the outermost (cheapest) check to the innermost.

| Layer | Where | What it catches | Result |
|---|---|---|---|
| Frontend | `UploadPanel.tsx` | Missing files: the "Upload & segment" button is disabled until all four (or the 4D file) are chosen; the Run button is disabled with no sample or while busy or when the model is not loaded | No request sent |
| Request validation | FastAPI type hints in `main.py` | Wrong `layer`, `axis`, `format`, `source`, `label_convention`, non-integer `index` | 422 |
| Form logic | `/predict` | Not exactly four modalities and no 4D file; both 4D and separate files | 422 |
| Upload checks | `_save_upload` | Wrong extension (400); file over `MAX_UPLOAD_MB` (413); `.nii.gz` without gzip magic bytes (400); corrupt gzip (400); header size not 348/540 (400, "not a valid NIfTI file") | 400 / 413 |
| Loading | `load_separate_modalities`, `load_msd_case` | Missing modality, not 3D, shape differs, affine differs ("not co-registered"), 4D file without 4 channels | 422 via `ValidationError` |
| Preprocessing | `validate_volumes`, `preprocess_case` | Shapes differ, too small, NaN/Inf, constant volume, brain mask under 1000 voxels | 422 |
| Labels | `msd_to_brats`, `validate_brats_labels`, shape check in `service.run` | Unexpected label values, label shape mismatch | 422 |
| Model availability | `service.load`, `service.run` | Weights missing or broken | `/health` says "degraded" with `model_error`; predictions return 503 |
| Unknown parse errors | catch-all in `/predict` | Anything nibabel cannot read | 400 "Could not read NIfTI input" |
| Retrieval | `result_dir`, `slice_png` | Malformed id (not 32 hex chars), unknown id, missing `gt.npy`, slice index out of range | 404 / 416 |

The status codes, in plain words:
- **400 Bad Request** — the file you sent is not what it claims to be.
- **404 Not Found** — no such prediction, sample or layer.
- **413 Payload Too Large** — the upload exceeds the size limit.
- **416 Range Not Satisfiable** — the slice index is outside the volume (for example axial 999 of 155).
- **422 Unprocessable Entity** — the request is well-formed but the content is invalid (wrong combination of files, unregistered scans, bad labels).
- **503 Service Unavailable** — the model is not loaded.

Two design points are worth defending in an interview:

1. **The server never crashes because the model failed to load.** `InferenceService.load()` catches the exception and stores `load_error`. The API stays up, `/health` reports `status: "degraded"`, and the frontend shows "Model not loaded: ..." in the header with an amber or red dot. A crash-on-startup would give the user nothing to look at.

2. **Errors are raised, never silently fixed.** If two modalities have different affines, the code refuses (`ValidationError("... not co-registered")`) instead of guessing a registration. In medical imaging a silent fix can produce a confident wrong answer.

On the frontend, `api.ts` turns every error into a readable message that `App.tsx` shows in a red status card. A failed slice image shows a small red error under that canvas.

What is **not** there [[PROPOSED]]: structured logging with request ids, error monitoring (for example Sentry), retries, and rate limiting. Errors currently go to the uvicorn console only.

## 5.10 How the system maintains consistency

"Consistency" means the different outputs never contradict each other. The project uses seven concrete mechanisms.

1. **Nested regions are enforced once, then reused everywhere.** Biologically, enhancing tumour (ET) is inside tumour core (TC), which is inside whole tumour (WT). The network predicts three independent sigmoid maps, so in rare voxels it could say "ET" but not "TC". `Predictor.predict` fixes this: it converts the thresholded regions to a BraTS label map with `regions_to_brats` (inner regions win) and back with `brats_to_regions`. The metrics, report volumes, the saved `pred.npy`, the NIfTI download and the 3D meshes all come from this one nested result, so the report can never say TC is bigger than WT. A test (`test_predicted_regions_are_nested`) checks this through the API.

2. **The same preprocessing for training and serving.** `preprocess_case` is imported by `scripts/prepare_data.py` (training cache), `scripts/evaluate.py` and `src/inference/predictor.py` (serving). Training-serving skew is impossible by construction.

3. **Atomic checkpoint saving.** `Trainer._save` writes `last.pt.tmp` and then calls `tmp.replace(last.pt)`. A rename is atomic on the same file system, so if training is killed mid-write, `last.pt` is either the complete old file or the complete new one, never half a file. This mattered: the training runs were interrupted several times by low-memory process kills and always resumed cleanly.

4. **Validated identifiers.** `valid_id` accepts only exactly 32 lowercase hex characters. A request such as `/results/..%2f..%2fetc` cannot escape the results folder, and every lookup goes through `result_dir`, which also requires `result.json` to exist (a half-written folder is treated as not found).

5. **One model user at a time.** `self._lock = threading.Lock()` wraps `predictor.predict`. Two simultaneous requests can never interleave on the GPU or fight over its memory.

6. **The mesh cache is derived, not edited.** `mesh_pred.json` is computed from `pred.npy` and only ever written once. If it is deleted, it is simply recomputed.

7. **The prediction id ties everything together.** The id is generated server-side (`uuid4`), used as the folder name, stored inside `result.json` and `report.json`, and put into the URL hash by the frontend. A reloaded page asks for exactly the same files.

> **Watch out:** One honest exception is documented in the code. The per-epoch validation used during *training* for early stopping uses the raw thresholded regions on the cropped cache, without hierarchy enforcement; the *reported* test metrics use the nested masks in the original grid. This is stated in `docs/PREPROCESSING_AND_EVALUATION.md`.

## 5.11 Potential bottlenecks

A **bottleneck** is the slowest or most limited part of a system, the part that caps everything else. Here they are, from most to least important.

1. **Inference is serialised.** There is one uvicorn worker (`--workers 1`) and a global lock around the model. If three users press Run at the same moment, the second waits for the first and the third waits for both. On CPU in Docker one case takes about 11 seconds, so the third user waits about 33 seconds. On the laptop GPU, warm model time is about 1.7 seconds. *Why it is like this:* one model copy in memory and no GPU memory fights. *Fix at scale:* [[PROPOSED]] a job queue plus several GPU workers (see Part 7).

2. **CPU-only Docker image.** The backend image installs CPU PyTorch. That keeps the image simple and runnable anywhere, but CPU inference is roughly an order of magnitude slower than the GPU.

3. **The request waits for the whole prediction.** `POST /predict` returns only after preprocessing, inference, metrics, report and file writes are done. With slow CPUs or many cases this would hit HTTP timeouts, which is why nginx sets `proxy_read_timeout 600s`. [[PROPOSED]] Return a job id immediately and let the client poll.

4. **Uploads go through the backend disk.** Files are streamed to a temporary folder in 1 MiB chunks, then read back by nibabel. Upload size is capped at 200 MB per file by default (`MAX_UPLOAD_MB`), and nginx allows request bodies up to 400 MB.

5. **Whole volumes in RAM.** One case means four float32 volumes (~136 MB), the preprocessed stack, three float32 probability volumes (~107 MB) and more. Fine for one request at a time; many parallel requests would need much more memory.

6. **First mesh request is slow.** Marching cubes on three regions with Gaussian smoothing runs on the first `GET /mesh`. The code bounds this with `step=2` downsampling and a `max_faces=60000` cap, and caches the result.

7. **Disk growth.** Each prediction folder holds about 40+ MB of `.npy` data. `_prune()` keeps only the newest `MAX_RESULTS` (50), so disk use stays bounded at a few GB.

8. **No horizontal scaling.** Results are on a local disk and the model is in one process's memory, so you cannot simply add a second server behind a load balancer: server B would not find server A's results. [[PROPOSED]] Shared object storage plus a metadata database would remove this limit.

## 5.12 The AI part of the architecture

![Figure: the inference pipeline inside Predictor.predict](ARCHITECTURE_DIAGRAMS/d13_inference_pipeline.mmd)

This diagram is the "AI workflow". It shows exactly where the neural network sits and where ordinary code takes over:
- `Predictor.predict` receives the four volumes.
- `preprocess_case` returns the cropped, normalised stack and the metadata needed to undo the crop.
- `predict_slices` loops over batches of 16 axial slices. For each slice z it stacks slices z-1, z, z+1 of all four modalities into 12 channels (`context_stack`, with edge slices repeated).
- The model runs, under bf16 autocast on a GPU.
- Sigmoid turns logits into probabilities between 0 and 1.
- `uncrop` pastes them back into the original 240 x 240 x 155 grid.
- A fixed 0.5 threshold, chosen in advance and never tuned on test data, makes binary masks.
- `regions_to_brats` and `brats_to_regions` enforce nesting.
- The last box makes the key point: **only the "model(x)" box is machine learning.** Everything after it — metrics, report sentences, PNGs, meshes — is deterministic code that always gives the same output for the same input.

## 5.13 Deployment architecture

![Figure: Docker Compose deployment](ARCHITECTURE_DIAGRAMS/d14_docker.mmd)

This diagram shows how the same components are packaged with Docker:
- The **frontend container** is built in two stages (`frontend/Dockerfile`). First `node:22-alpine` runs `npm ci` and `npm run build`. Then only the built static files are copied into `nginx:1.27-alpine`, which serves them and proxies `/api/` to `backend:8000`.
- The **backend container** is `python:3.12-slim` with CPU PyTorch. It runs uvicorn with one worker as a non-root user (`appuser`). A `HEALTHCHECK` calls `/health` every 30 seconds.
- The two containers talk over Docker's internal network, where the name `backend` resolves to the backend container.
- Storage is attached from outside:
  - the model directory from the host is mounted read-only at `/models`;
  - sample cases are mounted read-only at `/data/samples`;
  - results live in a named Docker volume `results` at `/data/results`, so they survive container restarts.
- The user's browser opens `localhost:8080` (or `FRONTEND_PORT`). The API can also be reached directly on `localhost:8000` (or `BACKEND_PORT`), for example for the interactive `/docs` page.

> **Interview tip:** If asked "why is the model not baked into the image?", answer: the image contains code only; the weights are mounted at run time. You can update the model by replacing one file, the image stays small, and the same image works with any compatible checkpoint.

## 5.14 Summary in one paragraph

The project is a **two-half system** connected by one weights file. The offline half (scripts using `src/`) prepares 484 patients, trains five experiments and picks E3 on validation data. The online half is a **three-tier web app**: a React frontend that only displays, a proxy that serves files and forwards `/api`, and a FastAPI backend whose service layer runs the shared `src/` inference code once per prediction, under a lock, and stores every output as files in a per-prediction folder. Errors are caught in layers and mapped to clear HTTP status codes; consistency comes from shared preprocessing, nested-region enforcement and atomic writes. Its main limits — one worker, CPU-only container, local disk — are deliberate choices for a single-user research prototype, and each has a known upgrade path.
