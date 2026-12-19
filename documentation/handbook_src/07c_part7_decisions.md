## 7.3 Serving, reporting and deployment decisions

Decisions 1 to 16 covered how the model was built and measured. The remaining decisions cover what happens after training: how a prediction is cleaned up, how it is explained in words, how the web service runs the model safely, where results are kept, how images reach the browser, and how the whole thing is packaged. These decisions matter in interviews because they show you can turn a trained network into a working system, not just a notebook result.

---

### Decision 17: Hierarchy enforcement as the only post-processing step

**DECISION:** After thresholding the three sigmoid outputs at 0.5, convert them to a single BraTS label map with `regions_to_brats` and then back to nested regions with `brats_to_regions`. No other post-processing (no connected-component filtering, no hole filling, no small-object removal) is applied. [[IMPLEMENTED]]

**WHY IT WAS NECESSARY:** The model predicts WT, TC and ET as three independent yes/no channels (Decision 9). Nothing in the network forces them to be nested, so a voxel can come out as "ET = yes, TC = no", which is anatomically impossible: enhancing tumour is by definition part of the tumour core. If such voxels are left in, the three region masks disagree with each other, the label map is ambiguous, and the reported volumes do not add up.

**CHOSEN APPROACH:** In `Predictor.predict` (`src/inference/predictor.py`), the raw binary regions go through `labelmap = regions_to_brats(raw)` and then `regions = brats_to_regions(labelmap)`. The first function writes labels in priority order (WT gives label 2, TC overrides with 1, ET overrides with 4), so the output is always one valid BraTS label per voxel. Converting back gives three masks that are nested by construction: ET is a subset of TC, which is a subset of WT. The test `test_predicted_regions_are_nested` in `tests/test_api.py` checks this property end to end: it sends synthetic phantom volumes through the API and asserts ET ⊆ TC ⊆ WT in the returned masks. The same conversion is used in `scripts/evaluate.py`, so the reported test metrics are computed on exactly what the web app would show.

> **Analogy:** Three inspectors each mark rooms in a building as "in the restricted zone", "in the high-security zone" and "in the vault". If the vault inspector marks a room that the high-security inspector did not, you resolve it by one fixed rule rather than leaving the map contradictory.

**ALTERNATIVE 1:** Connected-component post-processing, for example keeping only the largest WT component or deleting ET components below a voxel threshold. *Pros:* commonly used in BraTS challenge entries; can remove small false-positive islands and improve HD95 noticeably, because HD95 is very sensitive to a single stray blob far from the tumour. *Cons:* adds thresholds that must be tuned on validation data; can delete real satellite lesions; makes the system's behaviour harder to explain.

**ALTERNATIVE 2:** No post-processing at all — report the three raw channels. *Pros:* simplest; shows the pure model output. *Cons:* inconsistent region masks; the label map shown to the user would need an arbitrary tie-break anyway; reported volumes could violate ET ≤ TC ≤ WT.

**WHY THE CHOSEN APPROACH WON:** It fixes a logical error rather than tuning for a better score. It has no free parameters, so it cannot overfit the validation set, and the numbers in the README remain a fair picture of the network itself. It also keeps the output consistent everywhere: label map, region masks, volumes, meshes and report all agree.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** If the goal were a challenge leaderboard, I would add connected-component filtering and tune its thresholds on the validation split only, then report results both with and without it. The large ET HD95 mean (Decision 16) suggests small-component removal for ET could help, but that is a hypothesis, not a measured result. [[PROPOSED]]

**AT MILLIONS OF USERS:** Post-processing rules become part of the model version. They must be versioned, tested and monitored together with the weights, because changing one threshold changes every output.

**INTERVIEW QUESTION:** "Your model has three independent sigmoid outputs. How do you guarantee the regions are nested?"

**INTERVIEW ANSWER:** "I do not rely on the network for that. After thresholding at 0.5, I convert the three masks into a single BraTS label map with a fixed priority — enhancing over core over whole tumour — and then convert back. That makes nesting true by construction, and an API test checks it end to end on synthetic phantom volumes. I deliberately did not add connected-component filtering, because it introduces tuned thresholds; I would add it only with validation-tuned settings and report both versions."

---

### Decision 18: A deterministic, evidence-grounded report instead of generated text

**DECISION:** The text report is produced by plain Python (`build_report` in `src/reporting/report.py`) from measured quantities only. No language model is used to write it, at runtime or offline. [[IMPLEMENTED]]

**WHY IT WAS NECESSARY:** A user who uploads a scan wants more than coloured pixels: how large is each region, where is it, how confident is the model. But anything written about a brain scan can be mistaken for medical advice. The project has no paired radiology reports to learn from, so any free-form "radiology-style" text would be invented. The report had to be useful without claiming anything the system cannot support.

**CHOSEN APPROACH:** `build_report` takes the predicted regions, voxel spacing and probability maps and writes:

- the volume of each region in cm³, computed from voxel count times voxel volume;
- the bounding-box extent of the whole tumour in millimetres, and which side of the brain mask's midline its centroid lies on — explicitly labelled as an image-geometry statement, not anatomical localisation;
- the mean predicted probability inside each region, with an explicit note that the model was not calibrated, so these values show relative certainty only, not a probability of disease;
- when ground truth is supplied, Dice and HD95 per region;
- a fixed `DISCLAIMER` saying this is research prototype output and not a medical diagnosis.

A test in `tests/test_metrics_report.py` asserts that the report text contains none of the words "glioma", "grade", "diagnos", "prognos", "treatment" or "symptom", and that the disclaimer contains "not a medical diagnosis". So the safety rule is enforced by the test suite, not just by intention.

**ALTERNATIVE 1:** Ask a large language model to write a narrative report from the measurements. *Pros:* fluent, readable prose; can adapt tone. *Cons:* can hallucinate findings (tumour type, grade, mass effect) that were never measured; output varies between runs; needs an API key or a large local model; hard to test; raises cost and privacy questions because scan-derived data would leave the machine.

**ALTERNATIVE 2:** A model trained on image–report pairs (report generation). *Pros:* could describe findings in radiologist language. *Cons:* needs a dataset of paired MRI scans and radiology reports, which this project does not have and must not fabricate; clinically risky; far outside the scope of a segmentation project.

**WHY THE CHOSEN APPROACH WON:** Every sentence in the report can be traced to a number the code computed. The same input always gives the same report, so it can be unit-tested. It needs no network access and no extra model. It is honest about calibration. For a research prototype dealing with medical images, being correct and limited is far better than being fluent and possibly wrong.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** If a team had a validated clinical dataset, regulatory guidance and radiologist review, a language model could rephrase the structured findings into prose — with the structured numbers still shown and the model forbidden from adding facts. Even then I would keep the deterministic report as the source of truth. [[PROPOSED]]

**AT MILLIONS OF USERS:** Templates would need translation, versioning and audit logs showing which model and report version produced each output. Any clinical use would need regulatory approval, which is out of scope here.

**INTERVIEW QUESTION:** "Why didn't you use an LLM to generate the report? It would look much more impressive."

**INTERVIEW ANSWER:** "Because impressive and correct are different things in medical imaging. I have no paired radiology reports, so any generated clinical narrative would be unsupported. My report only states things I measured — volumes, extent, side of the midline in image geometry, mean confidence — and it says the confidence is uncalibrated. A test checks that words like 'glioma', 'grade' or 'diagnosis' never appear and that the disclaimer is present. If I added an LLM later, it would only rephrase the structured numbers, never add findings."

---

### Decision 19: FastAPI with `run_in_threadpool`, one global lock and a single worker

**DECISION:** The backend is a FastAPI app served by uvicorn with `--workers 1`. The model is loaded once at startup (lifespan). Heavy work — reading NIfTI files and running inference — is sent to a thread with `run_in_threadpool`, and inference is guarded by a `threading.Lock` (`self._lock` in `InferenceService`). [[IMPLEMENTED]]

**WHY IT WAS NECESSARY:** Inference on a whole volume takes from a few seconds on a GPU to much longer on a CPU. FastAPI runs request handlers on an event loop; if a handler blocks for that long, the whole server stops answering — even `/health` and slice-image requests for results that already exist. On the other hand, letting several inferences run at once would multiply memory use (the probability volumes alone are on the order of 100 MB per case, plus model activations) and, on a GPU, could run out of memory.

**CHOSEN APPROACH:**

- `lifespan` in `backend/app/main.py` builds the `InferenceService` and loads the checkpoint once. If loading fails, the error is stored in `service.load_error` and `/predict` returns **503** with that message instead of crashing the server.
- Upload handlers are `async`. File reading (`loader`) and `service.run` are called through `await run_in_threadpool(...)`, which runs them in Starlette's thread pool, so the event loop stays free.
- Inside `service.run`, `with self._lock:` wraps the inference. A second request waits for the first to finish rather than running in parallel.
- uvicorn is started with one worker process, so there is exactly one copy of the model in memory and one lock that every request sees.

> **Analogy:** A restaurant with one chef (the model) and a front desk (the event loop). The front desk keeps taking orders and handing out finished dishes; only the chef's work waits in a queue. Hiring a second front-desk clerk does not help if there is still one stove.

**ALTERNATIVE 1:** Several uvicorn or gunicorn worker processes. *Pros:* more parallelism for CPU-bound work; one crashed worker does not take down the others. *Cons:* each worker loads its own copy of the model; on a single GPU they compete for memory; a `threading.Lock` only works inside one process, so results and concurrency control would need a shared mechanism.

**ALTERNATIVE 2:** A job queue (for example Celery or RQ with Redis) and separate inference workers; the API returns a job id and the client polls. *Pros:* the standard design for long-running jobs; scales horizontally; survives client disconnects. *Cons:* adds a broker, a worker service and a polling protocol — three extra moving parts for a single-user demo.

**WHY THE CHOSEN APPROACH WON:** It is the smallest design that is correct for the expected load: one user at a time, one model, one machine. The server stays responsive while a prediction runs, memory use is bounded, and there is no extra infrastructure to install or explain. nginx's 600-second proxy timeout (Decision 23) is set long enough for a slow CPU inference to finish inside one HTTP request.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** As soon as more than a handful of people used it at once, or CPU inference time approached the proxy timeout, I would move to a queue with asynchronous jobs. [[PROPOSED]]

**AT MILLIONS OF USERS:** API servers would be stateless and horizontally scaled behind a load balancer. Inference would run on a pool of GPU workers fed by a queue, or on a dedicated serving system (Triton, TorchServe) with dynamic batching. Clients would get a job id and either poll or receive a notification. Autoscaling would follow queue length.

**INTERVIEW QUESTION:** "If inference is synchronous, why doesn't your server freeze while it runs?"

**INTERVIEW ANSWER:** "Because the blocking parts — reading the NIfTI files and running the model — are sent to a thread pool with `run_in_threadpool`, so the async event loop keeps serving other requests like health checks and slice images. Inference itself is protected by a lock, so only one runs at a time and memory stays bounded. I run a single uvicorn worker so there is one model copy and one lock. For real traffic I would replace this with a job queue and GPU workers."

---

### Decision 20: Results stored as files on disk, keyed by a random id, with pruning and a mesh cache

**DECISION:** Each prediction is stored in its own folder `RESULTS_DIR/<id>/`, where `<id>` is `uuid.uuid4().hex`. There is no database. Only the newest `MAX_RESULTS` folders (default 50) are kept. 3D meshes are computed on first request and cached as `mesh_<source>.json`. [[IMPLEMENTED]]

**WHY IT WAS NECESSARY:** After one prediction the browser makes many follow-up requests: slice images along three axes, the report, the 3D mesh, the downloadable segmentation. Re-running the model for each would be absurd, so the result must be stored somewhere. The stored data is mostly large arrays (a viewer volume of about 36 MB, a prediction label map of about 9 MB), which are poor fits for database rows.

**CHOSEN APPROACH:** `InferenceService.run` (in `backend/app/service.py`) writes into the folder:

| File | Content |
|---|---|
| `result.json` | Metadata, volumes, metrics, report |
| `view.npy` | Normalised image used for display |
| `pred.npy` / `gt.npy` | Predicted / ground-truth label maps |
| `prediction_seg.nii.gz` | Downloadable segmentation in the original space |
| `mesh_pred.json`, `mesh_gt.json` | Cached marching-cubes meshes |

Safety and housekeeping:

- `valid_id(pid)` accepts only 32-character lowercase hex strings, so a request like `/result/../../etc` can never become a file path. Invalid ids return **404**.
- `result_dir` also checks that `result.json` exists, so a half-written folder is not served.
- `_prune` sorts the result folders by modification time and deletes all but the newest `max_results`, so disk use is bounded (about 50 × 40+ MB, a few GB at most).
- `mesh()` returns the cached JSON if present; otherwise it computes meshes for WT, TC and ET, writes the cache and returns it.

In Docker the results folder is a named volume (`results`), so results survive container restarts.

**ALTERNATIVE 1:** A database (SQLite or PostgreSQL) for metadata plus files for arrays. *Pros:* queryable history, per-user ownership, transactional updates. *Cons:* a second storage system to keep consistent with the files; no query is actually needed in this app — every access is "get result by id".

**ALTERNATIVE 2:** Keep results in memory (a Python dict). *Pros:* fastest; no disk I/O. *Cons:* lost on restart; 50 results would need several GB of RAM; does not work with more than one process.

**WHY THE CHOSEN APPROACH WON:** The only access pattern is lookup by id, which a file system does perfectly. Files are easy to inspect while debugging, survive restarts, and need no extra service. Random 128-bit ids are practically impossible to guess or collide, the strict id check prevents path traversal, and pruning prevents the disk from filling up.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** With user accounts, I would add a database for ownership and history. With several servers, files would move to shared object storage. [[PROPOSED]]

**AT MILLIONS OF USERS:** Arrays in object storage (S3-style) with lifecycle rules instead of `_prune`; metadata in a database; signed, expiring URLs; authentication and per-user access control. Note a real limitation today: there is **no authentication**, so anyone who has a result id can view that result. The random id makes guessing impractical, but it is not access control. Medical data at scale would also require encryption at rest, audit logs and data-retention policies.

**INTERVIEW QUESTION:** "You have no database. Isn't that a problem?"

**INTERVIEW ANSWER:** "Not for this access pattern. Every read is 'fetch result X', and the payload is mostly large NumPy arrays, which belong in files anyway. Each result lives in a folder named by a random uuid4 hex; the id is validated as 32 hex characters before it ever touches the file system, old folders are pruned to a maximum of 50, and meshes are cached after the first computation. The honest gap is that there is no authentication — the id is unguessable but it is not a permission system. With users, I'd add a database for ownership and object storage for arrays."

---

### Decision 21: Slice images sent as grayscale PNGs with label values as pixels, coloured in the browser

**DECISION:** The endpoint for slices returns a single-channel 8-bit PNG (`Image.fromarray(..., mode="L")`) for one axis and index. For label maps, each pixel's value is the BraTS label itself (0, 1, 2, 4). The browser's `colorize` function in `SliceViewer.tsx` turns those values into coloured, semi-transparent overlays. Responses carry `Cache-Control: max-age=3600`. [[IMPLEMENTED]]

**WHY IT WAS NECESSARY:** The viewer lets the user scroll through around 155 axial slices (and 240 in the other two directions), toggle each region on and off and change overlay opacity. If the server drew coloured overlays, every toggle or opacity change would mean new server images for every slice. Sending the whole volume to the browser at once would mean tens of megabytes before anything appears.

**CHOSEN APPROACH:**

- `slice_png` in `service.py` reads `view.npy`, `pred.npy` or `gt.npy`, takes one 2D slice and encodes it as a grayscale PNG. PNG compression is lossless, so label values arrive exactly, and mostly-empty label slices compress to very small files.
- An index outside the volume raises an error that the API returns as **416** (range not satisfiable); an unknown id or source returns **404**.
- In the browser, `colorize(bmp, visible, opacity)` reads the pixel values from an `ImageBitmap` and paints each label with its region colour, skipping regions that are switched off. It is wrapped in `useMemo`, so recolouring happens only when the label image, visibility or opacity changes — with no new network request.
- The one-hour cache header lets the browser reuse slices it has already downloaded when the user scrolls back.

**ALTERNATIVE 1:** Server-side rendering of coloured overlays (RGBA PNGs). *Pros:* simplest browser code. *Cons:* every visibility or opacity change needs new server requests; larger images; more server CPU.

**ALTERNATIVE 2:** Send the whole volume once (raw binary or a compressed NIfTI) and slice it in the browser, as dedicated viewers such as NiiVue do. *Pros:* instant scrolling after the download; no per-slice requests. *Cons:* a large initial download; more complex client code; WebGL-based tooling.

**WHY THE CHOSEN APPROACH WON:** It splits the work by what each side is good at: the server owns the data and does exact slicing; the client owns presentation and reacts instantly to UI changes. Images are small, lossless and cacheable, and the client code stays a few dozen lines of Canvas work.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** For radiologist-grade use — fast scrolling, window/level, multiplanar views of very large volumes — I would load the volume into a WebGL viewer such as NiiVue. [[PROPOSED]]

**AT MILLIONS OF USERS:** Slices are immutable once a result exists, so they could be served from a CDN with long cache lifetimes; or they could be pre-rendered into tiles at prediction time.

**INTERVIEW QUESTION:** "Why does your PNG endpoint return grey images when the UI shows red, yellow and blue?"

**INTERVIEW ANSWER:** "Because the grey value is the label. Each pixel carries the BraTS label — 0, 1, 2 or 4 — in a lossless single-channel PNG. The browser colours those values on a canvas, so toggling a region or changing opacity is instant and needs no new request. The server stays responsible only for exact data, and the browser caches slices for an hour."

---

### Decision 22: A CPU-only Docker image, model mounted read-only, non-root user and a healthcheck

**DECISION:** `backend/Dockerfile` builds from `python:3.12-slim`, installs the CPU build of PyTorch, runs as an unprivileged user `appuser`, and declares a `HEALTHCHECK` that calls `/health`. The model checkpoint is not baked into the image; `docker-compose.yml` mounts it read-only at `/models` (`:ro`), and the checkpoint path is given by `MODEL_CHECKPOINT=/models/model.pt`. [[IMPLEMENTED]]

**WHY IT WAS NECESSARY:** The project should run on any machine for a reviewer or recruiter, most of which have no NVIDIA GPU. The CUDA build of PyTorch is several gigabytes. Model weights change more often than the code and are published separately (on Kaggle). And a server that accepts uploaded files from the network should not run as root.

**CHOSEN APPROACH:**

- `pip install torch --index-url https://download.pytorch.org/whl/cpu` installs the much smaller CPU-only build; `DEVICE=cpu` is set in the environment.
- Only `src/`, `backend/` and `configs/` are copied — no data, no checkpoints, no caches.
- `useradd -m appuser` and `USER appuser`; only `/data` is writable by that user.
- `HEALTHCHECK` every 30 seconds, with a 40-second start period so the model has time to load.
- Compose mounts the model folder and the sample folder read-only, and uses a named volume `results` for outputs.
- The command is uvicorn with `--workers 1` (Decision 19).

**ALTERNATIVE 1:** A CUDA base image with the GPU build of PyTorch. *Pros:* inference is many times faster. *Cons:* a far larger image; needs the NVIDIA container toolkit and a compatible driver on the host; fails on most laptops. The Dockerfile comment points to this as the GPU option. [[PROPOSED]]

**ALTERNATIVE 2:** Copy the checkpoint into the image. *Pros:* one self-contained artifact; no mount to configure. *Cons:* every model update means rebuilding and redistributing the image; weights inside the image are harder to swap or audit; a bigger image.

**WHY THE CHOSEN APPROACH WON:** It runs everywhere, the image stays reasonably small, and code and weights can be updated independently. Read-only mounts mean even a compromised process cannot alter the model or the sample data. Running as non-root and having a healthcheck are basic production habits that cost one line each.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** On a GPU server, the CUDA image. For a fully offline hand-over (for example a hospital network without internet), baking a pinned checkpoint into a signed image could make sense.

**AT MILLIONS OF USERS:** Images built in CI, scanned for vulnerabilities and pushed to a registry; Kubernetes with readiness and liveness probes based on `/health`; GPU node pools; model weights pulled from a model registry with version pinning; secrets from a secret manager.

**INTERVIEW QUESTION:** "Why is the model not inside your Docker image?"

**INTERVIEW ANSWER:** "Because code and weights have different lifecycles. The image holds the code and a CPU-only PyTorch so it runs on any machine; the checkpoint is mounted read-only at `/models`, so I can swap models without rebuilding and the container cannot modify them. The container also runs as a non-root user and has a healthcheck with a start period that covers model loading."

---

### Decision 23: The same preprocessing code for training, evaluation and serving

**DECISION:** All three paths — building the training cache (`scripts/prepare_data.py`), test evaluation (`scripts/evaluate.py`) and live inference (`Predictor` in `src/inference/predictor.py`, used by the backend) — call the same functions: `load_msd_case` / file loading, `preprocess_case` and `uncrop` in `src/data/preprocess.py`. The crop size comes from the same config. [[IMPLEMENTED]]

**WHY IT WAS NECESSARY:** A model only works on inputs that look like its training data. If serving code reimplements preprocessing — a different crop centre, normalisation over the whole volume instead of the brain, a different clip value, a different channel order — predictions quietly get worse with no error message. This "training–serving skew" is one of the most common causes of models that score well offline and fail in production.

**CHOSEN APPROACH:** `preprocess_case(case_id, vols, affine, zooms, label=None, crop=CROP)` does everything: orientation, brain mask, brain-masked z-score with clipping to ±5, brain-centred 192 × 192 crop, and it returns `CaseMeta` with the crop offsets. `uncrop` uses those offsets to place predictions back on the original 240 × 240 × 155 grid. `prepare_data.py` calls it before writing the float16 cache; `evaluate.py` and `Predictor.predict` call it on raw volumes. The backend adds only input-format handling in front (four separate files or one 4D file, MSD vs BraTS label convention), then hands the same arrays to the same function.

> **Analogy:** A bakery that uses one recipe card for the test kitchen and the shop. If the shop rewrote the recipe from memory, the cakes would taste different even with the same oven.

**ALTERNATIVE 1:** Separate, simplified preprocessing in the web backend. *Pros:* the backend could be independent of the training package. *Cons:* two implementations that can drift apart; bugs show up as lower accuracy, not as errors.

**ALTERNATIVE 2:** Export preprocessing into the model graph (for example via TorchScript or ONNX) so the served model takes raw volumes. *Pros:* a single artifact that cannot be skewed. *Cons:* the steps use SciPy and NumPy operations (masking, cropping by bounding box) that are awkward to export; extra engineering for little benefit at this scale.

**WHY THE CHOSEN APPROACH WON:** One implementation means one place to fix bugs and one set of tests. Evaluation numbers are computed through exactly the same path the web app uses, including `uncrop` and hierarchy enforcement (Decision 17), so the reported test Dice really describes what a user receives.

**WHEN I WOULD CHOOSE AN ALTERNATIVE:** If the model had to run in an environment without Python — a browser, a mobile device or a C++ inference server — preprocessing would have to be reimplemented or exported, and then I would add parity tests comparing both implementations on the same cases. [[PROPOSED]]

**AT MILLIONS OF USERS:** Preprocessing would be versioned together with the model, recorded in each result's metadata, and checked in CI with golden-file tests. Monitoring would watch input statistics (intensity ranges, voxel spacing, orientation) for drift from the training distribution, for example scans from a new scanner vendor.

**INTERVIEW QUESTION:** "How do you prevent training–serving skew?"

**INTERVIEW ANSWER:** "By not having two implementations. The cache builder, the evaluation script and the live predictor all call the same `preprocess_case` and `uncrop` functions with the same config, so the crop, normalisation and channel layout are identical. My test metrics are even computed through the same predictor path as the web app. If I ever had to port preprocessing to another runtime, I'd add parity tests on reference cases."

---

## 7.4 All decisions at a glance

| # | Decision | Main reason | Main trade-off |
|---|---|---|---|
| 1 | MSD Task01 dataset | Open licence, no gatekeeping | Not the latest BraTS release |
| 2 | Patient-level split, fixed seed | No leakage | One split, no cross-validation |
| 3 | 2.5D, 12 channels | 3D context at 2D cost | Limited z context |
| 4 | 192 brain-centred crop | Less background, less compute | Needs `uncrop` offsets |
| 5 | Brain-masked z-score, clip ±5 | Scanner-independent intensities | Depends on the brain mask |
| 6 | float16 cache, seek+read | Fast, low-RAM loading | ~21 GB on disk |
| 7 | Tumour oversampling | Class imbalance | Shifted slice distribution |
| 8 | Hybrid Swin from scratch | Global context, full control | No pretrained weights |
| 9 | Sigmoid nested regions | Matches the WT/TC/ET metrics | Needs hierarchy enforcement |
| 10 | Dice + Focal | Overlap + hard voxels | Not significant vs Dice + BCE |
| 11 | AdamW, cosine, bf16, accumulation | Stable, fast training | More settings to explain |
| 12 | Early stopping on validation | Avoid overfitting, fair selection | Small validation set |
| 13 | Atomic resumable checkpoints | Survive interruptions | Extra disk writes |
| 14 | Threaded loader + GPU augment | Keep the GPU busy | Custom code |
| 15 | TSA with learned-token control | Test text conditioning fairly | Result was negative |
| 16 | BraTS evaluation + bootstrap | Honest, comparable metrics | Harsh empty-mask penalty |
| 17 | Hierarchy enforcement only | Logical consistency, no tuning | Small islands remain |
| 18 | Deterministic report | No invented findings | Less fluent text |
| 19 | Threadpool + lock + 1 worker | Responsive, bounded memory | One inference at a time |
| 20 | Results as files, uuid ids | Simple, fits lookup-by-id | No auth, no query |
| 21 | Label-valued PNG slices | Instant client recolouring | One request per slice |
| 22 | CPU Docker, read-only model | Runs anywhere, safe | Slow CPU inference |
| 23 | Shared preprocessing | No training–serving skew | Backend depends on `src/` |

The common thread through all 23 decisions is the same: choose the simplest design that is correct for the actual problem, measure instead of assuming, and write down exactly when that choice would stop being right.
